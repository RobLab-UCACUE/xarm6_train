#!/usr/bin/env bash
# Compila y sube el firmware del Soft Gripper al ESP32 usando arduino-cli.
# Detecta automaticamente el puerto del ESP32 aunque cambie (/dev/ttyUSB*, /dev/ttyACM*).
# Uso:
#   bash flash_esp32.sh                     # detecta puerto, compila y sube
#   bash flash_esp32.sh --port /dev/ttyUSB1 # fuerza un puerto especifico
#   bash flash_esp32.sh --compile-only      # solo compilar

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKETCH_DIR="${SCRIPT_DIR}/firmware/softgripper_esp32"
PORT=""
FQBN="esp32:esp32:esp32"
COMPILE_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port|-p)     PORT="$2"; shift 2 ;;
    --fqbn)        FQBN="$2"; shift 2 ;;
    --compile-only) COMPILE_ONLY=1; shift ;;
    -h|--help)
      sed -n '2,7p' "$0"
      exit 0
      ;;
    *) echo "Argumento desconocido: $1" >&2; exit 1 ;;
  esac
done

echo "[1/2] Compilando ${SKETCH_DIR} (${FQBN})..."
arduino-cli compile --fqbn "${FQBN}" --warnings all "${SKETCH_DIR}"

if [[ "${COMPILE_ONLY}" -eq 1 ]]; then
  echo "Compilacion exitosa (--compile-only)."
  exit 0
fi

if [[ -z "${PORT}" ]]; then
  PORT="$(python3 "${SCRIPT_DIR}/gripper_control.py" detect 2>/dev/null || true)"
  if [[ -z "${PORT}" ]]; then
    # Respaldo si el ESP32 tiene otro firmware o esta en modo bootloader
    PORT="$(python3 - <<'EOF'
import sys
from serial.tools import list_ports
vids = {0x10C4, 0x303A, 0x1A86, 0x0403}
for p in list_ports.comports():
    if p.vid in vids:
        print(p.device)
        sys.exit(0)
for p in list_ports.comports():
    if p.device.startswith(("/dev/ttyUSB", "/dev/ttyACM")):
        print(p.device)
        sys.exit(0)
EOF
)"
  fi
fi

if [[ -z "${PORT}" || ! -e "${PORT}" ]]; then
  echo "ERROR: No se detecto ningun ESP32 conectado en /dev/ttyUSB* ni /dev/ttyACM*." >&2
  exit 1
fi

if [[ ! -r "${PORT}" || ! -w "${PORT}" ]]; then
  echo "ERROR: Sin permisos de lectura/escritura en ${PORT}." >&2
  echo "Ejecuta primero:" >&2
  echo "  sudo usermod -aG dialout \$USER   # permanente (reiniciar sesion)" >&2
  echo "  sudo chmod a+rw ${PORT}            # inmediato para esta sesion" >&2
  exit 2
fi

echo "[2/2] Subiendo firmware al ESP32 detectado en ${PORT}..."
arduino-cli upload --fqbn "${FQBN}" --port "${PORT}" "${SKETCH_DIR}"
echo "Carga completada con exito en ${PORT}."
