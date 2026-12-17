#!/usr/bin/env python3
"""Controlador USB-Serial y banco de caracterizacion (Fase 0) para Soft Gripper ESP32.

Implementa el protocolo de la Seccion 4.4 de la Guia Sim-to-Real:
  PC -> ESP32: CMD:HOME, CMD:OPEN, CMD:CLOSE, CMD:POS:<0..100>, CMD:STOP, CMD:PING
  Auxiliares Fase 0: CMD:JOG:<delta>, CMD:ZERO, CMD:ENABLE:<0|1>, CMD:CURR_TEST:<steps>
  ESP32 -> PC: ACK:<cmd>, STAT:state=<STATE>,pos_pct=<0..100>,steps=<int>,curr_ma=<int>,err=<int>

Uso rapido:
  python3 gripper_control.py                     # Modo interactivo
  python3 gripper_control.py --port /dev/ttyUSB0 monitor
  python3 gripper_control.py home
  python3 gripper_control.py pos 50
  python3 gripper_control.py curr-test --steps 500 --csv firma.csv
  python3 gripper_control.py benchmark --cycles 5
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import queue
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

try:
    import serial
    from serial.tools import list_ports
except ImportError as exc:
    raise SystemExit(
        "Falta pyserial. Instalalo con: pip3 install pyserial"
    ) from exc


ERROR_LABELS = {
    0: "NONE",
    1: "HOME_TIMEOUT",
    2: "OVERCURRENT",
    3: "INVALID_CMD",
    4: "NOT_CALIBRATED",
}


@dataclass(frozen=True)
class GripperTelemetry:
    state: str
    pos_pct: int
    steps: int
    curr_ma: int
    err: int
    timestamp_s: float
    seq: int = 0

    @property
    def err_name(self) -> str:
        return ERROR_LABELS.get(self.err, f"UNKNOWN({self.err})")

    def format_line(self) -> str:
        return (
            f"state={self.state:<12} "
            f"pos={self.pos_pct:3d}% "
            f"steps={self.steps:5d} "
            f"curr={self.curr_ma:4d} mA "
            f"err={self.err}({self.err_name})"
        )


@dataclass(frozen=True)
class CurrentSample:
    t_ms: int
    step: int
    mv: float
    ma: float


def parse_stat_line(
    line: str, now_s: Optional[float] = None, seq: int = 0
) -> Optional[GripperTelemetry]:
    """Parsea una linea STAT:state=...,pos_pct=...,steps=...,curr_ma=...,err=..."""
    if not line.startswith("STAT:"):
        return None
    body = line[5:].strip()
    fields = {}
    for pair in body.split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        fields[k.strip()] = v.strip()

    required = ("state", "pos_pct", "steps", "curr_ma", "err")
    if not all(k in fields for k in required):
        return None

    try:
        return GripperTelemetry(
            state=fields["state"],
            pos_pct=int(fields["pos_pct"]),
            steps=int(fields["steps"]),
            curr_ma=int(fields["curr_ma"]),
            err=int(fields["err"]),
            timestamp_s=time.monotonic() if now_s is None else now_s,
            seq=seq,
        )
    except ValueError:
        return None


def parse_curr_line(line: str) -> Optional[CurrentSample]:
    """Parsea una linea CURR:t_ms=...,step=...,mv=...,ma=..."""
    if not line.startswith("CURR:"):
        return None
    body = line[5:].strip()
    fields = {}
    for pair in body.split(","):
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        fields[k.strip()] = v.strip()

    try:
        return CurrentSample(
            t_ms=int(fields["t_ms"]),
            step=int(fields["step"]),
            mv=float(fields["mv"]),
            ma=float(fields["ma"]),
        )
    except (KeyError, ValueError):
        return None


ESP32_USB_VIDS = {
    0x10C4,  # Silicon Labs CP210x
    0x303A,  # Espressif native USB
    0x1A86,  # QinHeng CH340 / CH9102
    0x0403,  # FTDI
}


def list_candidate_ports() -> List[str]:
    """Lista puertos serie candidatos ordenados por probabilidad de ser el ESP32."""
    preferred: List[str] = []
    fallback: List[str] = []
    seen = set()

    if os.path.exists("/dev/softgripper"):
        real = os.path.realpath("/dev/softgripper")
        preferred.append("/dev/softgripper")
        seen.add("/dev/softgripper")
        seen.add(real)

    for p in list_ports.comports():
        dev = p.device
        if not dev or dev in seen:
            continue
        desc = f"{p.description or ''} {p.manufacturer or ''}".lower()
        is_esp_bridge = (p.vid in ESP32_USB_VIDS) or any(
            tag in desc for tag in ("cp210", "silicon labs", "ch340", "ch341", "ch9102", "ftdi", "esp32", "espressif")
        )
        if is_esp_bridge:
            preferred.append(dev)
            seen.add(dev)
        elif dev.startswith(("/dev/ttyUSB", "/dev/ttyACM")):
            fallback.append(dev)
            seen.add(dev)

    for dev in sorted(glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")):
        if dev not in seen:
            fallback.append(dev)
            seen.add(dev)

    return sorted(preferred) + sorted(fallback)


def probe_esp32_gripper_port(port: str, baud: int = 115200, probe_timeout_s: float = 0.8) -> bool:
    """Verifica activamente que en `port` responde el firmware del Soft Gripper ESP32."""
    if not os.path.exists(port) or not os.access(port, os.R_OK | os.W_OK):
        return False
    ser: Optional[serial.Serial] = None
    try:
        ser = serial.Serial()
        ser.port = port
        ser.baudrate = baud
        ser.timeout = 0.08
        ser.write_timeout = 0.3
        # Evitar reset por DTR/RTS cuando el driver lo permite para sondeo rapido
        ser.dtr = False
        ser.rts = False
        ser.open()

        ser.reset_input_buffer()
        ser.write(b"CMD:ID\nCMD:PING\n")
        ser.flush()

        deadline = time.monotonic() + probe_timeout_s
        resent = False
        while time.monotonic() < deadline:
            raw = ser.readline()
            if raw:
                line = raw.decode("utf-8", errors="ignore").strip()
                if (
                    line.startswith("ID:SOFT_GRIPPER_ESP32")
                    or line == "ACK:CMD:ID"
                    or line == "ACK:CMD:PING"
                    or line.startswith("STAT:state=")
                ):
                    return True
            elif not resent and (deadline - time.monotonic()) < (probe_timeout_s * 0.5):
                # Reintento por si el ESP32 estaba terminando de arrancar
                ser.write(b"CMD:ID\nCMD:PING\n")
                ser.flush()
                resent = True
        return False
    except (serial.SerialException, OSError):
        return False
    finally:
        if ser and ser.is_open:
            try:
                ser.close()
            except Exception:
                pass


def detect_serial_port(baud: int = 115200, active_probe: bool = True) -> str:
    """Detecta automaticamente el puerto actual del Soft Gripper ESP32 aunque cambie de /dev/ttyUSB*."""
    candidates = list_candidate_ports()
    if not candidates:
        raise FileNotFoundError(
            "No se encontro ningun puerto USB-Serial (/dev/ttyUSB* o /dev/ttyACM*). "
            "Verifica el cable USB del ESP32."
        )

    unreadable = [p for p in candidates if not os.access(p, os.R_OK | os.W_OK)]
    readable = [p for p in candidates if os.access(p, os.R_OK | os.W_OK)]

    if not readable and unreadable:
        first = unreadable[0]
        raise PermissionError(
            f"Se encontro {first}, pero sin permisos de lectura/escritura.\n"
            f"Ejecuta en tu terminal:\n"
            f"  sudo usermod -aG dialout $USER   # permanente (requiere reiniciar sesion)\n"
            f"  sudo chmod a+rw {first}           # inmediato para esta sesion"
        )

    if active_probe:
        # 1er intento rapido (ESP32 ya arrancado)
        for port in readable:
            if probe_esp32_gripper_port(port, baud=baud, probe_timeout_s=0.6):
                return port
        # 2do intento mas largo por si el puerto causo reset al abrirse
        for port in readable:
            if probe_esp32_gripper_port(port, baud=baud, probe_timeout_s=1.8):
                return port

    return readable[0]


class SoftGripperClient:
    """Cliente robusto con auto-deteccion de puerto, heartbeat y reconexion dinamica."""

    def __init__(
        self,
        port: Optional[str] = None,
        baud: int = 115200,
        heartbeat_period_s: float = 0.5,
        auto_reconnect: bool = True,
        auto_rediscover: bool = True,
    ) -> None:
        self.requested_port = port
        self.port: str = port or ""
        self.baud = baud
        self.heartbeat_period_s = heartbeat_period_s
        self.auto_reconnect = auto_reconnect
        self.auto_rediscover = auto_rediscover

        self._ser: Optional[serial.Serial] = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._state_cond = threading.Condition(self._state_lock)

        self._running = False
        self._reader_thread: Optional[threading.Thread] = None
        self._hb_thread: Optional[threading.Thread] = None

        self._latest_telemetry: Optional[GripperTelemetry] = None
        self._last_rx_monotonic: float = 0.0
        self._rx_seq: int = 0
        self._ack_queue: "queue.Queue[Tuple[str, int]]" = queue.Queue()
        self._cfg_queue: "queue.Queue[str]" = queue.Queue()
        self._cal_queue: "queue.Queue[str]" = queue.Queue()
        self._curr_queue: "queue.Queue[str]" = queue.Queue()
        self._curr_capture_active = False
        self.last_cal_report: Optional[str] = None

    def _open_serial(self, port: str) -> serial.Serial:
        ser = serial.Serial()
        ser.port = port
        ser.baudrate = self.baud
        ser.timeout = 0.1
        ser.write_timeout = 1.0
        ser.dtr = False
        ser.rts = False
        ser.open()
        return ser

    def connect(self, wait_boot_s: float = 2.0) -> None:
        if not self.requested_port or self.requested_port.lower() == "auto":
            self.port = detect_serial_port(baud=self.baud, active_probe=True)
        else:
            self.port = self.requested_port

        try:
            self._ser = self._open_serial(self.port)
        except PermissionError as exc:
            raise PermissionError(
                f"Sin permisos para abrir {self.port}.\n"
                f"Ejecuta en tu terminal:\n"
                f"  sudo usermod -aG dialout $USER   # permanente (requiere reiniciar sesion)\n"
                f"  sudo chmod a+rw {self.port}       # inmediato para esta sesion"
            ) from exc

        self._running = True
        self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._reader_thread.start()

        # Esperar telemetria inicial tras abrir el puerto
        deadline = time.monotonic() + wait_boot_s
        while time.monotonic() < deadline:
            if self.latest_telemetry is not None:
                break
            time.sleep(0.05)

        if self.heartbeat_period_s > 0:
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._hb_thread.start()

    def close(self) -> None:
        self._running = False
        if self._hb_thread and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=1.0)
        if self._reader_thread and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        with self._write_lock:
            if self._ser and self._ser.is_open:
                self._ser.close()
            self._ser = None

    def __enter__(self) -> "SoftGripperClient":
        self.connect()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def latest_telemetry(self) -> Optional[GripperTelemetry]:
        with self._state_lock:
            return self._latest_telemetry

    @property
    def is_link_alive(self) -> bool:
        return (time.monotonic() - self._last_rx_monotonic) < 1.5

    def _try_reconnect(self) -> None:
        old_port = self.port
        with self._write_lock:
            if self._ser:
                try:
                    self._ser.close()
                except Exception:
                    pass
                self._ser = None
        while self._running:
            try:
                target_port = self.port
                if self.auto_rediscover or not os.path.exists(target_port):
                    target_port = detect_serial_port(baud=self.baud, active_probe=True)
                ser = self._open_serial(target_port)
                with self._write_lock:
                    self._ser = ser
                    self.port = target_port
                if target_port != old_port:
                    print(
                        f"\n[RECONECTADO] ESP32 detectado automaticamente en nuevo puerto: {target_port}",
                        file=sys.stderr,
                    )
                return
            except Exception:
                time.sleep(0.35)

    def _reader_loop(self) -> None:
        while self._running:
            ser = self._ser
            if ser is None or not ser.is_open:
                if self.auto_reconnect:
                    self._try_reconnect()
                else:
                    time.sleep(0.1)
                continue

            try:
                raw = ser.readline()
            except (serial.SerialException, OSError):
                if self.auto_reconnect:
                    self._try_reconnect()
                else:
                    break
                continue

            if not raw:
                continue

            line = raw.decode("utf-8", errors="ignore").strip()
            if not line:
                continue

            now = time.monotonic()
            self._last_rx_monotonic = now
            self._rx_seq += 1
            seq = self._rx_seq

            if line.startswith("STAT:"):
                tel = parse_stat_line(line, now, seq=seq)
                if tel is not None:
                    with self._state_cond:
                        self._latest_telemetry = tel
                        self._state_cond.notify_all()
            elif line.startswith("ACK:"):
                self._ack_queue.put((line, seq))
            elif line.startswith("CFG:"):
                self._cfg_queue.put(line)
            elif line.startswith("CAL:"):
                self._cal_queue.put(line)
            elif line.startswith(("CURR:", "CURR_TEST:")):
                if self._curr_capture_active:
                    self._curr_queue.put(line)

    def _heartbeat_loop(self) -> None:
        while self._running:
            time.sleep(self.heartbeat_period_s)
            if not self._running:
                break
            try:
                self._write_raw("CMD:PING")
            except Exception:
                pass

    def _write_raw(self, cmd: str) -> None:
        payload = (cmd.strip() + "\n").encode("ascii")
        with self._write_lock:
            if self._ser is None or not self._ser.is_open:
                raise RuntimeError("Puerto serial no conectado")
            self._ser.write(payload)
            self._ser.flush()

    def _drain_acks(self) -> None:
        while True:
            try:
                self._ack_queue.get_nowait()
            except queue.Empty:
                break

    def send_command_with_seq(self, cmd: str, ack_timeout_s: float = 1.0) -> Tuple[str, int]:
        """Envia un comando y devuelve (ack, seq) para sincronizar telemetria posterior."""
        expected_ack = f"ACK:{cmd}"
        self._drain_acks()
        self._write_raw(cmd)

        deadline = time.monotonic() + ack_timeout_s
        while time.monotonic() < deadline:
            remaining = max(0.01, deadline - time.monotonic())
            try:
                ack, seq = self._ack_queue.get(timeout=remaining)
            except queue.Empty:
                break
            if ack == expected_ack or ack.startswith("ACK:ERR:"):
                return ack, seq
            if cmd == "CMD:PING" and ack == "ACK:CMD:PING":
                return ack, seq
        raise TimeoutError(f"Sin respuesta ACK para '{cmd}' tras {ack_timeout_s:.1f} s")

    def send_command(self, cmd: str, ack_timeout_s: float = 1.0) -> str:
        """Envia un comando y espera su ACK correspondiente (ignorando ACK:CMD:PING)."""
        ack, _ = self.send_command_with_seq(cmd, ack_timeout_s=ack_timeout_s)
        return ack

    def wait_for_states(
        self,
        target_states: Tuple[str, ...],
        timeout_s: float = 8.0,
        min_seq: int = 0,
        track_current: bool = False,
    ) -> GripperTelemetry:
        deadline = time.monotonic() + timeout_s
        last_seen_seq = -1
        curr_values: List[int] = []
        with self._state_cond:
            while True:
                tel = self._latest_telemetry
                if tel is not None and tel.seq > min_seq and tel.seq != last_seen_seq:
                    last_seen_seq = tel.seq
                    if track_current:
                        curr_values.append(tel.curr_ma)
                    if tel.state in target_states or tel.state == "FAULT":
                        if track_current and curr_values:
                            self.last_motion_curr_range = (min(curr_values), max(curr_values))
                        return tel
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    if track_current and curr_values:
                        self.last_motion_curr_range = (min(curr_values), max(curr_values))
                    raise TimeoutError(
                        f"Timeout ({timeout_s:.1f} s) esperando estados {target_states}. "
                        f"Ultimo: {tel.format_line() if tel else 'ninguno'}"
                    )
                self._state_cond.wait(timeout=min(remaining, 0.2))

    # --- Comandos de alto nivel (Seccion 4.4) ---
    def ping(self) -> bool:
        ack = self.send_command("CMD:PING", ack_timeout_s=1.0)
        return ack == "ACK:CMD:PING"

    def stop(self) -> str:
        return self.send_command("CMD:STOP", ack_timeout_s=1.0)

    def home(self, wait: bool = True, timeout_s: float = 8.0) -> Tuple[float, Optional[GripperTelemetry]]:
        self.last_motion_curr_range: Optional[Tuple[int, int]] = None
        t0 = time.monotonic()
        _, ack_seq = self.send_command_with_seq("CMD:HOME")
        if not wait:
            return 0.0, self.latest_telemetry
        tel = self.wait_for_states(
            ("OPEN", "UNCALIBRATED", "FAULT"),
            timeout_s=timeout_s,
            min_seq=ack_seq,
            track_current=True,
        )
        return time.monotonic() - t0, tel

    def calibrate(
        self,
        park_pct: int = 50,
        wait: bool = True,
        timeout_s: float = 14.0,
    ) -> Tuple[float, Optional[GripperTelemetry]]:
        """Calibracion completa de 2 extremos (ABIERTO 0% -> CERRADO 100% -> park_pct, default 50%)."""
        park_pct = max(0, min(100, int(park_pct)))
        self.last_motion_curr_range = None
        self.last_cal_report = None
        while not self._cal_queue.empty():
            self._cal_queue.get_nowait()
        t0 = time.monotonic()
        cmd = f"CMD:CALIBRATE:{park_pct}"
        ack, ack_seq = self.send_command_with_seq(cmd)
        if ack.startswith("ACK:ERR:"):
            _, ack_seq = self.send_command_with_seq("CMD:HOME")
        if not wait:
            return 0.0, self.latest_telemetry
        expected = ("OPEN", "CLOSED", "UNCALIBRATED", "FAULT")
        tel = self.wait_for_states(
            expected,
            timeout_s=timeout_s,
            min_seq=ack_seq,
            track_current=True,
        )
        try:
            self.last_cal_report = self._cal_queue.get_nowait()
        except queue.Empty:
            pass
        return time.monotonic() - t0, tel

    def open_gripper(self, wait: bool = True, timeout_s: float = 6.0) -> Tuple[float, Optional[GripperTelemetry]]:
        t0 = time.monotonic()
        _, ack_seq = self.send_command_with_seq("CMD:OPEN")
        if not wait:
            return 0.0, self.latest_telemetry
        tel = self.wait_for_states(("OPEN", "UNCALIBRATED", "FAULT"), timeout_s=timeout_s, min_seq=ack_seq)
        return time.monotonic() - t0, tel

    def close_gripper(self, wait: bool = True, timeout_s: float = 6.0) -> Tuple[float, Optional[GripperTelemetry]]:
        t0 = time.monotonic()
        _, ack_seq = self.send_command_with_seq("CMD:CLOSE")
        if not wait:
            return 0.0, self.latest_telemetry
        tel = self.wait_for_states(("CLOSED", "UNCALIBRATED", "FAULT"), timeout_s=timeout_s, min_seq=ack_seq)
        return time.monotonic() - t0, tel

    def set_pos(self, pct: int, wait: bool = True, timeout_s: float = 6.0) -> Tuple[float, Optional[GripperTelemetry]]:
        pct = max(0, min(100, int(pct)))
        t0 = time.monotonic()
        _, ack_seq = self.send_command_with_seq(f"CMD:POS:{pct}")
        if not wait:
            return 0.0, self.latest_telemetry
        expected = ("OPEN",) if pct == 0 else ("CLOSED",)
        tel = self.wait_for_states(expected + ("UNCALIBRATED", "FAULT"), timeout_s=timeout_s, min_seq=ack_seq)
        return time.monotonic() - t0, tel

    # --- Comandos auxiliares de Fase 0 ---
    def zero(self) -> Optional[GripperTelemetry]:
        _, ack_seq = self.send_command_with_seq("CMD:ZERO")
        return self.wait_for_states(("OPEN",), timeout_s=1.5, min_seq=ack_seq)

    def set_enable(self, enabled: bool) -> str:
        return self.send_command(f"CMD:ENABLE:{1 if enabled else 0}")

    def get_config(self, timeout_s: float = 1.5) -> str:
        while not self._cfg_queue.empty():
            self._cfg_queue.get_nowait()
        self.send_command("CMD:CONFIG")
        try:
            return self._cfg_queue.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError("Sin respuesta CFG del ESP32") from exc

    def set_max_steps(self, steps: int, timeout_s: float = 1.5) -> str:
        while not self._cfg_queue.empty():
            self._cfg_queue.get_nowait()
        self.send_command(f"CMD:SET_MAX:{int(steps)}")
        try:
            return self._cfg_queue.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError("Sin respuesta CFG tras SET_MAX") from exc

    def set_home_ma(self, ma: int, timeout_s: float = 1.5) -> str:
        while not self._cfg_queue.empty():
            self._cfg_queue.get_nowait()
        self.send_command(f"CMD:SET_HOME_MA:{int(ma)}")
        try:
            return self._cfg_queue.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError("Sin respuesta CFG tras SET_HOME_MA") from exc

    def set_delta_ma(self, delta_ma: int, timeout_s: float = 1.5) -> str:
        while not self._cfg_queue.empty():
            self._cfg_queue.get_nowait()
        self.send_command(f"CMD:SET_DELTA_MA:{int(delta_ma)}")
        try:
            return self._cfg_queue.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError("Sin respuesta CFG tras SET_DELTA_MA") from exc

    def set_invert_dir(self, invert: bool, timeout_s: float = 1.5) -> str:
        while not self._cfg_queue.empty():
            self._cfg_queue.get_nowait()
        self.send_command(f"CMD:INVERT_DIR:{1 if invert else 0}")
        try:
            return self._cfg_queue.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError("Sin respuesta CFG tras INVERT_DIR") from exc

    def jog(self, delta_steps: int, wait: bool = True, timeout_s: float = 6.0) -> Tuple[float, Optional[GripperTelemetry]]:
        t0 = time.monotonic()
        _, ack_seq = self.send_command_with_seq(f"CMD:JOG:{int(delta_steps)}")
        if not wait:
            return 0.0, self.latest_telemetry
        tel = self.wait_for_states(("OPEN", "CLOSED", "UNCALIBRATED", "FAULT"), timeout_s=timeout_s, min_seq=ack_seq)
        return time.monotonic() - t0, tel

    def run_current_signature_test(
        self,
        steps: int = -500,
        period_us: int = 800,
        csv_path: Optional[str] = None,
        timeout_s: float = 8.0,
    ) -> Tuple[List[CurrentSample], str]:
        """Ejecuta prueba de firma MAX471 bidireccional (-steps=ABRIR/CCW, +steps=CERRAR/CW)."""
        while not self._curr_queue.empty():
            self._curr_queue.get_nowait()
        self._curr_capture_active = True
        samples: List[CurrentSample] = []
        stop_reason = "COMPLETED"

        try:
            self.send_command(f"CMD:CURR_TEST:{int(steps)}:{int(period_us)}")
            deadline = time.monotonic() + timeout_s
            while time.monotonic() < deadline:
                try:
                    line = self._curr_queue.get(timeout=0.2)
                except queue.Empty:
                    continue

                if line == "CURR_TEST:END":
                    break
                if line.startswith("CURR_TEST:STOP_REASON="):
                    stop_reason = line.split("=", 1)[1].strip()
                elif line.startswith("CURR:"):
                    s = parse_curr_line(line)
                    if s is not None:
                        samples.append(s)
        finally:
            self._curr_capture_active = False

        if csv_path and samples:
            with open(csv_path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["t_ms", "step", "mv", "ma"])
                for s in samples:
                    writer.writerow([s.t_ms, s.step, f"{s.mv:.1f}", f"{s.ma:.1f}"])

        return samples, stop_reason


def summarize_current_signature(samples: List[CurrentSample], stop_reason: str) -> str:
    """Analiza la firma MAX471 segun el criterio Caso A vs Caso B de la Seccion 4.3.1."""
    if len(samples) < 5:
        return f"Muestras insuficientes ({len(samples)}), motivo={stop_reason}."

    # Ignorar primeros 120 ms de arranque (Seccion 4.3.1)
    post_startup = [s for s in samples if s.t_ms >= 120]
    if len(post_startup) < 4:
        post_startup = samples

    mid = max(2, len(post_startup) // 2)
    free_seg = post_startup[:mid]
    v_libre = statistics.median(s.mv for s in free_seg)
    ma_libre = statistics.median(s.ma for s in free_seg)
    noise_peak_mv = max(abs(s.mv - v_libre) for s in free_seg)

    v_tope = max(s.mv for s in post_startup)
    ma_tope = max(s.ma for s in post_startup)
    delta_mv = v_tope - v_libre
    delta_ma = ma_tope - ma_libre

    lines = [
        f"Muestras recolectadas: {len(samples)} (motivo fin: {stop_reason})",
        f"Base en recorrido libre (V_libre): {v_libre:.1f} mV (~{ma_libre:.1f} mA), ruido pico: ±{noise_peak_mv:.1f} mV",
        f"Pico observado (V_tope):           {v_tope:.1f} mV (~{ma_tope:.1f} mA)",
        f"Salto observado (V_tope - V_libre): {delta_mv:.1f} mV (~{delta_ma:.1f} mA)",
    ]

    if delta_mv >= (noise_peak_mv + 150.0):
        rec_ma = ma_libre + 0.60 * delta_ma
        lines.append(
            f"--> CASO A viable (salto limpio >= ruido + 150 mV). "
            f"Umbral recomendado HOME_STOP_CURRENT_MA = {rec_ma:.0f} mA"
        )
    else:
        lines.append(
            "--> CASO B recomendado (salto < ruido + 150 mV; comun con TB6600 chopper). "
            "Instalar microswitch NC en GPIO 33 (USE_LIMIT_SWITCH = true) y dejar MAX471 como corte de seguridad."
        )
    return "\n".join(lines)


def _print_calibration_result(label: str, dt: float, tel: Optional[GripperTelemetry], client: SoftGripperClient) -> None:
    extra = ""
    if getattr(client, "last_motion_curr_range", None):
        cmin, cmax = client.last_motion_curr_range
        extra = f" | curr: {cmin}..{cmax} mA"
    print(f"{label} en {dt:.3f} s -> {tel.format_line() if tel else ''}{extra}")
    if getattr(client, "last_cal_report", None):
        print(f"  Detalle 2 extremos: {client.last_cal_report}")
    if tel and tel.state == "FAULT" and tel.err == 1:
        print(
            "  Aviso: HOME_TIMEOUT (err=1). Verifica sentido con 'dir' (horario=cerrar, antihorario=abrir), "
            "ajusta 'delta <mA>' (ej. 80) o revisa 't -500' / 't 500'."
        )


def run_dir_test(client: SoftGripperClient, steps: int = 100) -> None:
    print(f"Moviendo +{steps} pasos (debe girar en sentido HORARIO = CERRAR)...")
    dt, tel = client.jog(steps)
    print(f"  Listo ({dt:.3f} s): {tel.format_line() if tel else ''}")
    ans = input("¿Giro en sentido HORARIO (CERRAR)? [s/n]: ").strip().lower()
    if ans in ("n", "no"):
        cfg = client.get_config()
        curr_inv = "invert_dir=1" in cfg
        new_inv = not curr_inv
        print("Invirtiendo sentido de giro en el ESP32...")
        print(" ", client.set_invert_dir(new_inv))
        print(f"NOTA: Para hacerlo permanente en firmware, pon DEFAULT_INVERT_DIR = {'true' if new_inv else 'false'} en softgripper_esp32.ino.")
    else:
        print("Perfecto: sentido confirmado (HORARIO = cerrar, ANTIHORARIO = abrir).")


def run_interactive(client: SoftGripperClient) -> None:
    print(f"\n=== Control Interactivo Soft Gripper (ESP32 en {client.port}) ===")
    print("Convencion: ANTIHORARIO = ABRIR (0%), HORARIO = CERRAR (100%)")
    print("Comandos:")
    print("  cal [pct]             -> Calibracion 2 extremos (0%->100%->Home 50% por defecto)")
    print("  home                  -> Homing rapido al tope abierto (0%) y estaciona en 50%")
    print("  dir                   -> Verificar sentido de giro (horario=cerrar / invertir si esta al reves)")
    print("  inv <0|1>             -> Invertir direccion manualmente (0=normal, 1=invertido)")
    print("  o | open              -> Abrir gripper a 0% (CMD:OPEN)")
    print("  c | close             -> Cerrar gripper a 100% (CMD:CLOSE)")
    print("  p <0..100>            -> Mover a porcentaje exacto (CMD:POS:<pct>)")
    print("  j <+/-pasos>          -> Jog manual seguro (+cerrar/horario, -abrir/antihorario)")
    print("  z | zero              -> Fijar posicion actual como 0 (OPEN)")
    print("  e <0|1>               -> Deshabilitar (0) o habilitar (1) torque del TB6600")
    print("  cfg                   -> Ver configuracion activa (max_steps, invert_dir, delta_ma, sw)")
    print("  max <pasos>           -> Ajustar STEPS_MAX_UTILES manualmente")
    print("  delta <mA>            -> Ajustar salto adaptativo de corriente (default 140 mA)")
    print("  s | stop              -> Parada inmediata (CMD:STOP)")
    print("  t [+/-pasos] [us]     -> Prueba firma MAX471 (-500=abrir, +500=cerrar, periodo_us opcional)")
    print("  b [ciclos]            -> Medir T_cierre y T_apertura en N ciclos (default 5)")
    print("  m                     -> Monitor en vivo 20 Hz (Ctrl+C vuelve al menu)")
    print("  status                -> Mostrar puerto y ultima telemetria")
    print("  q | quit              -> Salir\n")

    while True:
        try:
            raw = input("gripper> ").strip()
        except EOFError:
            break
        except KeyboardInterrupt:
            print("\nEnviando CMD:STOP por seguridad...")
            try:
                client.stop()
            except Exception:
                pass
            continue

        if not raw:
            continue

        parts = raw.split()
        cmd = parts[0].lower()

        try:
            if cmd in ("q", "quit", "exit"):
                break
            elif cmd in ("status", "st"):
                tel = client.latest_telemetry
                print(f"[{client.port}] {tel.format_line() if tel else 'Sin telemetria aun.'}")
            elif cmd in ("s", "stop"):
                print(client.stop())
            elif cmd in ("cal", "calibrate", "calibrar"):
                park = int(parts[1]) if len(parts) >= 2 else 50
                print(f"Ejecutando calibracion 2 extremos (ABIERTO -> CERRADO -> {park}%)...")
                dt, tel = client.calibrate(park_pct=park)
                _print_calibration_result("Calibracion 2 extremos", dt, tel, client)
            elif cmd in ("h", "home"):
                print("Ejecutando homing (ABIERTO 0% -> Home 50%)...")
                dt, tel = client.home()
                _print_calibration_result("Homing", dt, tel, client)
            elif cmd in ("dir", "dir-test"):
                run_dir_test(client)
            elif cmd in ("inv", "invert-dir") and len(parts) >= 2:
                inv = parts[1] not in ("0", "false", "off")
                print(client.set_invert_dir(inv))
            elif cmd in ("delta", "set-delta-ma") and len(parts) >= 2:
                print(client.set_delta_ma(int(parts[1])))
            elif cmd in ("o", "open"):
                dt, tel = client.open_gripper()
                print(f"OPEN en {dt:.3f} s -> {tel.format_line() if tel else ''}")
            elif cmd in ("c", "close"):
                dt, tel = client.close_gripper()
                print(f"CLOSE en {dt:.3f} s -> {tel.format_line() if tel else ''}")
            elif cmd in ("p", "pos") and len(parts) >= 2:
                pct = int(parts[1])
                dt, tel = client.set_pos(pct)
                print(f"POS:{pct}% en {dt:.3f} s -> {tel.format_line() if tel else ''}")
            elif cmd in ("j", "jog") and len(parts) >= 2:
                delta = int(parts[1])
                dt, tel = client.jog(delta)
                print(f"JOG {delta:+d} en {dt:.3f} s -> {tel.format_line() if tel else ''}")
            elif cmd in ("z", "zero"):
                tel = client.zero()
                print(f"ZERO aplicado -> {tel.format_line() if tel else ''}")
            elif cmd in ("e", "enable") and len(parts) >= 2:
                en = parts[1] not in ("0", "false", "off")
                print(client.set_enable(en))
            elif cmd in ("cfg", "config"):
                print(client.get_config())
            elif cmd in ("max", "set-max") and len(parts) >= 2:
                print(client.set_max_steps(int(parts[1])))
            elif cmd in ("t", "test", "curr-test"):
                steps = int(parts[1]) if len(parts) >= 2 else -500
                period = int(parts[2]) if len(parts) >= 3 else 800
                label = "CERRAR/HORARIO" if steps > 0 else "ABRIR/ANTIHORARIO"
                print(f"Iniciando prueba de firma ({steps:+d} pasos -> {label}, {period} us/paso)...")
                samples, reason = client.run_current_signature_test(steps=steps, period_us=period)
                print(summarize_current_signature(samples, reason))
            elif cmd in ("b", "bench", "benchmark"):
                cycles = int(parts[1]) if len(parts) >= 2 else 5
                run_benchmark(client, cycles)
            elif cmd in ("m", "monitor"):
                run_monitor(client)
            else:
                print("Comando no reconocido. Usa: cal, o, c, p 50, j 50, z, cfg, s, status, q.")
        except KeyboardInterrupt:
            print("\nInterrumpido! Enviando CMD:STOP...")
            try:
                client.stop()
            except Exception:
                pass
        except Exception as exc:
            print(f"Error: {exc}")


def run_monitor(client: SoftGripperClient) -> None:
    print("Monitor en vivo (Ctrl+C para detener):")
    try:
        while True:
            tel = client.latest_telemetry
            link = "OK" if client.is_link_alive else "RECONECTANDO"
            if tel:
                sys.stdout.write(f"\r[{client.port} | {link}] {tel.format_line()}   ")
            else:
                sys.stdout.write(f"\r[{client.port} | {link}] Esperando telemetria...   ")
            sys.stdout.flush()
            time.sleep(0.05)
    except KeyboardInterrupt:
        print()


def run_benchmark(client: SoftGripperClient, cycles: int) -> None:
    """Mide T_cierre y T_apertura en N ciclos (Seccion 4.3.3)."""
    t_close: List[float] = []
    t_open: List[float] = []
    print(f"Ejecutando {cycles} ciclos OPEN -> CLOSE -> OPEN para caracterizar tiempos...")
    for idx in range(1, cycles + 1):
        dt_c, tel_c = client.close_gripper()
        if tel_c and tel_c.state != "CLOSED":
            print(f"Ciclo {idx} abortado en CLOSE: {tel_c.format_line()}")
            return
        t_close.append(dt_c)
        time.sleep(0.2)

        dt_o, tel_o = client.open_gripper()
        if tel_o and tel_o.state != "OPEN":
            print(f"Ciclo {idx} abortado en OPEN: {tel_o.format_line()}")
            return
        t_open.append(dt_o)
        print(f"  Ciclo {idx}/{cycles}: T_cierre={dt_c:.3f} s, T_apertura={dt_o:.3f} s")
        time.sleep(0.2)

    print("\nResumen Fase 0 (para Isaac Lab):")
    print(
        f"  T_cierre:   media={statistics.mean(t_close):.3f} s "
        f"(min={min(t_close):.3f}, max={max(t_close):.3f})"
    )
    print(
        f"  T_apertura: media={statistics.mean(t_open):.3f} s "
        f"(min={min(t_open):.3f}, max={max(t_open):.3f})"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Controlador Python USB-Serial para Soft Gripper (ESP32 + TB6600 + MAX471)"
    )
    parser.add_argument(
        "--port",
        "-p",
        default=None,
        help="Puerto serial del ESP32 (auto-detectado por defecto, ej. /dev/ttyUSB0)",
    )
    parser.add_argument("--baud", "-b", type=int, default=115200, help="Baudrate (default: 115200)")
    parser.add_argument(
        "--no-heartbeat",
        action="store_true",
        help="Desactivar envio automatico de CMD:PING cada 500 ms",
    )

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("interactive", help="Consola interactiva de control (por defecto)")
    sub.add_parser("detect", help="Detectar automaticamente el puerto actual del ESP32")
    sub.add_parser("status", help="Imprimir estado actual del gripper")
    sub.add_parser("monitor", help="Monitorizar telemetria en vivo a 20 Hz")
    sub.add_parser("ping", help="Verificar enlace con CMD:PING")
    p_cal = sub.add_parser(
        "calibrate",
        aliases=["calibrar", "cal"],
        help="Calibracion completa 2 extremos (ABIERTO 0% -> CERRADO 100% -> --park pct)",
    )
    p_cal.add_argument(
        "--park",
        type=int,
        default=50,
        help="Porcentaje donde estacionar al terminar (default: 50=Home, 0=OPEN)",
    )
    sub.add_parser("home", help="Homing al tope abierto (0%) y estaciona en 50% (CMD:HOME)")
    sub.add_parser("dir-test", help="Verificar si HORARIO cierra y ANTIHORARIO abre")

    p_inv = sub.add_parser("invert-dir", help="Invertir sentido de giro (0=normal, 1=invertido)")
    p_inv.add_argument("state", type=int, choices=(0, 1), help="1=invertir, 0=normal")
    sub.add_parser("open", help="Abrir gripper completamente (CMD:OPEN)")
    sub.add_parser("close", help="Cerrar gripper completamente (CMD:CLOSE)")
    sub.add_parser("stop", help="Parada inmediata de emergencia (CMD:STOP)")
    sub.add_parser("zero", help="Fijar posicion actual como paso=0 (CMD:ZERO)")

    p_pos = sub.add_parser("pos", help="Mover a porcentaje de cierre 0..100")
    p_pos.add_argument("pct", type=int, help="Porcentaje de cierre (0=abierto, 100=cerrado)")

    p_jog = sub.add_parser("jog", help="Mover pasos relativos (+cierra, -abre)")
    p_jog.add_argument("steps", type=int, help="Cantidad de pasos (-500..+500)")

    p_en = sub.add_parser("enable", help="Energizar (1) o liberar (0) bobinas del TB6600")
    p_en.add_argument("state", type=int, choices=(0, 1), help="1=energizado, 0=libre")

    sub.add_parser("config", help="Leer configuracion activa del firmware y estado del microswitch")

    p_max = sub.add_parser("set-max", help="Ajustar STEPS_MAX_UTILES en RAM (50..4000)")
    p_max.add_argument("steps", type=int, help="Pasos utiles maximos de cierre")

    p_hma = sub.add_parser("set-home-ma", help="Ajustar umbral HOME_STOP_CURRENT_MA en RAM")
    p_hma.add_argument("ma", type=int, help="Umbral en mA")

    p_dma = sub.add_parser("set-delta-ma", help="Ajustar salto adaptativo de corriente (mA) para detectar topes")
    p_dma.add_argument("ma", type=int, help="Salto sobre corriente libre en mA (ej. 80..200)")

    p_ct = sub.add_parser("curr-test", help="Prueba de firma MAX471 (-steps=abrir, +steps=cerrar)")
    p_ct.add_argument("--steps", type=int, default=-500, help="Pasos con signo (-500=abrir, +500=cerrar)")
    p_ct.add_argument("--period-us", type=int, default=800, help="Periodo por paso en us (800=1250p/s recomendado)")
    p_ct.add_argument("--csv", default=None, help="Archivo CSV opcional para guardar la curva")

    p_bm = sub.add_parser("benchmark", help="Medir T_cierre y T_apertura en N ciclos (Seccion 4.3.3)")
    p_bm.add_argument("--cycles", type=int, default=5, help="Numero de ciclos (default: 5)")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    cmd = args.command or "interactive"

    if cmd == "detect":
        try:
            port = detect_serial_port(baud=args.baud, active_probe=True)
            print(port)
            return 0
        except Exception as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    hb = 0.0 if args.no_heartbeat else 0.5
    auto_rediscover = (args.port is None) or (str(args.port).lower() == "auto")

    try:
        with SoftGripperClient(
            port=args.port,
            baud=args.baud,
            heartbeat_period_s=hb,
            auto_rediscover=auto_rediscover,
        ) as client:
            print(f"Conectado a ESP32 en {client.port} @ {args.baud} bps.")

            if cmd == "interactive":
                run_interactive(client)
            elif cmd == "status":
                tel = client.latest_telemetry
                print(tel.format_line() if tel else "Sin telemetria recibida.")
            elif cmd == "monitor":
                run_monitor(client)
            elif cmd == "ping":
                ok = client.ping()
                print("PING OK" if ok else "PING FALLIDO")
                return 0 if ok else 1
            elif cmd in ("calibrate", "calibrar", "cal"):
                dt, tel = client.calibrate(park_pct=args.park)
                _print_calibration_result("CALIBRATE", dt, tel, client)
            elif cmd == "home":
                dt, tel = client.home()
                _print_calibration_result("HOME", dt, tel, client)
            elif cmd == "dir-test":
                run_dir_test(client)
            elif cmd == "invert-dir":
                print(client.set_invert_dir(bool(args.state)))
            elif cmd == "open":
                dt, tel = client.open_gripper()
                print(f"OPEN en {dt:.3f} s -> {tel.format_line() if tel else ''}")
            elif cmd == "close":
                dt, tel = client.close_gripper()
                print(f"CLOSE en {dt:.3f} s -> {tel.format_line() if tel else ''}")
            elif cmd == "stop":
                print(client.stop())
            elif cmd == "zero":
                tel = client.zero()
                print(f"ZERO -> {tel.format_line() if tel else ''}")
            elif cmd == "pos":
                dt, tel = client.set_pos(args.pct)
                print(f"POS:{args.pct}% en {dt:.3f} s -> {tel.format_line() if tel else ''}")
            elif cmd == "jog":
                dt, tel = client.jog(args.steps)
                print(f"JOG:{args.steps:+d} en {dt:.3f} s -> {tel.format_line() if tel else ''}")
            elif cmd == "enable":
                print(client.set_enable(bool(args.state)))
            elif cmd == "config":
                print(client.get_config())
            elif cmd == "set-max":
                print(client.set_max_steps(args.steps))
            elif cmd == "set-home-ma":
                print(client.set_home_ma(args.ma))
            elif cmd == "set-delta-ma":
                print(client.set_delta_ma(args.ma))
            elif cmd == "curr-test":
                samples, reason = client.run_current_signature_test(
                    steps=args.steps, period_us=args.period_us, csv_path=args.csv
                )
                print(summarize_current_signature(samples, reason))
                if args.csv and samples:
                    print(f"Datos guardados en: {args.csv}")
            elif cmd == "benchmark":
                run_benchmark(client, args.cycles)
    except PermissionError as exc:
        print(f"ERROR DE PERMISOS:\n{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
