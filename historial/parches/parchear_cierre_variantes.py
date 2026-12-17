"""Parche: variantes de cierre de la pinza (politica / pestillo / regla) y limite de velocidad de la placa.

Archivos que toca (con respaldo previo en ~/xarm6_lab/historial/respaldos/):
  - xarm6_tasks/acciones_pinza3.py : campos pestillo_politica y placa_vel_max, pestillo, rampa de la placa.
  - xarm6_tasks/lift_pinza3_cfg.py : la linea de gripper_action lee XARM_CIERRE y XARM_PLACA_VEL.

Sin XARM_CIERRE ni XARM_PLACA_VEL el comportamiento es el de antes (XARM_SIN_L3 sigue mandando).
  XARM_CIERRE=politica  : la politica decide, sin pestillo (comportamiento actual con XARM_SIN_L3=1).
  XARM_CIERRE=pestillo  : la politica decide; una vez que pide cerrar (accion < 0) queda cerrada hasta el reinicio.
  XARM_CIERRE=regla     : cierre automatico (auto_cierre) sin inclinacion (L3 off) y sin reapertura.
  XARM_PLACA_VEL=<m/s>  : velocidad maxima del objetivo de la placa (0 = apagado; 0.056 = carrera de 45 mm en 0,8 s).

Uso:
  python3 ~/xarm6_lab/historial/parches/parchear_cierre_variantes.py
"""
import argparse
import os
import shutil
import sys

MARCA = "pestillo_politica"


def reemplazar_una_vez(texto, viejo, nuevo, etiqueta):
    n = texto.count(viejo)
    if n != 1:
        print(f"[P] ERROR: ancla '{etiqueta}' aparece {n} veces (se esperaba 1). No se toca nada.")
        sys.exit(1)
    return texto.replace(viejo, nuevo)


def insertar_tras_linea(texto, prefijo, lineas_nuevas, etiqueta):
    lineas = texto.split("\n")
    idx = [i for i, l in enumerate(lineas) if l.startswith(prefijo)]
    if len(idx) != 1:
        print(f"[P] ERROR: ancla '{etiqueta}' aparece {len(idx)} veces (se esperaba 1). No se toca nada.")
        sys.exit(1)
    i = idx[0]
    return "\n".join(lineas[: i + 1] + lineas_nuevas + lineas[i + 1 :])


def parchear_acciones(t):
    # (a) estado de la rampa de la placa
    t = insertar_tras_linea(
        t,
        "        self._gracia = torch.zeros(",
        ["        self._placa_cmd = torch.full((self.num_envs,), float(cfg.placa_abre), device=self.device)  # objetivo de placa con rampa (placa_vel_max)"],
        "init _gracia",
    )
    # (b) pestillo en la rama de la politica
    t = reemplazar_una_vez(
        t,
        "        else:\n            cierra = actions[:, 0] < 0\n",
        "        elif self.cfg.pestillo_politica:\n"
        "            self._cerrada = self._cerrada | (actions[:, 0] < 0)  # pestillo: cerrada hasta el reinicio del episodio\n"
        "            cierra = self._cerrada\n"
        "        else:\n"
        "            cierra = actions[:, 0] < 0\n",
        "rama politica",
    )
    # (c) rampa de la placa tras fijar el objetivo (una vez por paso de politica)
    t = reemplazar_una_vez(
        t,
        "            torch.full_like(self._placa_obj, float(self.cfg.placa_abre)),\n        )\n",
        "            torch.full_like(self._placa_obj, float(self.cfg.placa_abre)),\n        )\n"
        "        if self.cfg.placa_vel_max > 0.0:  # limite de velocidad: el objetivo avanza como mucho vel_max * step_dt por paso de politica\n"
        "            paso = float(self.cfg.placa_vel_max) * float(self._env.step_dt)\n"
        "            self._placa_cmd = self._placa_cmd + torch.clamp(self._placa_obj - self._placa_cmd, -paso, paso)\n"
        "        else:\n"
        "            self._placa_cmd = self._placa_obj.clone()\n",
        "torch.where placa",
    )
    # (d) apply_actions usa el objetivo con rampa
    t = reemplazar_una_vez(
        t,
        "objetivo = torch.cat([self._placa_obj[:, None], dedo[:, None]",
        "objetivo = torch.cat([self._placa_cmd[:, None], dedo[:, None]",
        "apply_actions",
    )
    # (e) reset
    t = reemplazar_una_vez(
        t,
        "        self._placa_obj[env_ids] = float(self.cfg.placa_abre)\n",
        "        self._placa_obj[env_ids] = float(self.cfg.placa_abre)\n        self._placa_cmd[env_ids] = float(self.cfg.placa_abre)\n",
        "reset placa_abre",
    )
    t = reemplazar_una_vez(
        t,
        "            self._placa_obj[pon] = float(self.cfg.placa_cierra)\n",
        "            self._placa_obj[pon] = float(self.cfg.placa_cierra)\n            self._placa_cmd[pon] = float(self.cfg.placa_cierra)\n",
        "reset L4",
    )
    # (f) campos del cfg
    t = insertar_tras_linea(
        t,
        "    auto_incl_max_deg: float",
        [
            "    pestillo_politica: bool = False  # 17-dic: si True (y sin auto_cierre), una orden de cerrar de la politica queda latcheada hasta el reinicio",
            "    placa_vel_max: float = 0.0  # 17-dic: m/s, velocidad maxima del objetivo de la placa (0 = apagado = salto instantaneo)",
        ],
        "cfg auto_incl_max_deg",
    )
    return t


def parchear_cfg(t):
    lineas = t.split("\n")
    idx = [i for i, l in enumerate(lineas) if "self.actions.gripper_action = AcoplePinza3Cfg(" in l]
    if len(idx) != 1:
        print(f"[P] ERROR: la linea de gripper_action aparece {len(idx)} veces (se esperaba 1). No se toca nada.")
        sys.exit(1)
    i = idx[0]
    original = lineas[i]
    sangria = original[: len(original) - len(original.lstrip())]
    nuevo = [
        sangria + "_cierre = _os.environ.get('XARM_CIERRE', '')  # '' = comportamiento previo (XARM_SIN_L3); 'politica' | 'pestillo' | 'regla'",
        sangria + "_vel_placa = float(_os.environ.get('XARM_PLACA_VEL', '0'))  # m/s; 0 = apagado",
        sangria + "if _cierre == 'regla':",
        sangria + "    self.actions.gripper_action = AcoplePinza3Cfg(asset_name=\"robot\", auto_cierre=True, auto_incl_max_deg=0.0, auto_reabre=10.0, placa_vel_max=_vel_placa)",
        sangria + "elif _cierre in ('politica', 'pestillo'):",
        sangria + "    self.actions.gripper_action = AcoplePinza3Cfg(asset_name=\"robot\", auto_cierre=False, pestillo_politica=(_cierre == 'pestillo'), placa_vel_max=_vel_placa)",
        sangria + "else:",
        sangria + "    self.actions.gripper_action = AcoplePinza3Cfg(asset_name=\"robot\", auto_cierre=_os.environ.get('XARM_SIN_L3', '0') != '1', auto_incl_max_deg=8.0, placa_vel_max=_vel_placa)  # B1 andamio; B2: quitar auto_cierre",
    ]
    return "\n".join(lineas[:i] + nuevo + lineas[i + 1 :])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.expanduser("~/xarm6_lab/xarm6_tasks"))
    ap.add_argument("--respaldos", default=os.path.expanduser("~/xarm6_lab/historial/respaldos"))
    args = ap.parse_args()

    f_acc = os.path.join(args.dir, "acciones_pinza3.py")
    f_cfg = os.path.join(args.dir, "lift_pinza3_cfg.py")
    for f in (f_acc, f_cfg):
        if not os.path.isfile(f):
            print(f"[P] ERROR: no existe {f}")
            sys.exit(1)

    with open(f_acc, encoding="utf-8") as fh:
        t_acc = fh.read()
    with open(f_cfg, encoding="utf-8") as fh:
        t_cfg = fh.read()

    if MARCA in t_acc:
        print("[P] acciones_pinza3.py ya tiene el parche (pestillo_politica). No se hace nada.")
        sys.exit(0)

    n_acc = parchear_acciones(t_acc)
    n_cfg = parchear_cfg(t_cfg)

    os.makedirs(args.respaldos, exist_ok=True)
    resp = {}
    for f in (f_acc, f_cfg):
        destino = os.path.join(args.respaldos, os.path.basename(f) + ".pre_cierre_variantes")
        shutil.copy2(f, destino)
        resp[f] = destino
        print(f"[P] respaldo: {destino}")

    with open(f_acc, "w", encoding="utf-8") as fh:
        fh.write(n_acc)
    with open(f_cfg, "w", encoding="utf-8") as fh:
        fh.write(n_cfg)

    try:
        for f in (f_acc, f_cfg):
            with open(f, encoding="utf-8") as fh:
                compile(fh.read(), f, "exec")
    except Exception as e:  # noqa: BLE001
        print(f"[P] ERROR al compilar, restaurando respaldos: {e}")
        for f, r in resp.items():
            shutil.copy2(r, f)
        sys.exit(1)
    print("[P] OK: parche aplicado y compilado. Sin XARM_CIERRE/XARM_PLACA_VEL el comportamiento no cambia.")


if __name__ == "__main__":
    main()
