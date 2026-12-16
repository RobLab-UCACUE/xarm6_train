# -*- coding: utf-8 -*-
"""16-dic: conecta el costo por cambio brusco de la accion de la pinza (traspaso_pinza3.cambio_accion_pinza) a lift_pinza3_cfg.py,
apagado por defecto. Uso:  python3 parchear_cambio_pinza.py [ruta_cfg]
Respaldo .pre_cambio_pinza16dic (solo si no existe), verifica anclas, idempotente. Activar:  XARM_COSTO_CAMBIO_PINZA=<peso> (ej. 5)
"""
import os
import shutil
import sys

ruta = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
txt = open(ruta, encoding="utf-8").read()
if "XARM_COSTO_CAMBIO_PINZA" in txt:
    print("[P] ya estaba parchado; no se cambia nada")
    sys.exit(0)

lineas = txt.split("\n")
i_var = [i for i, l in enumerate(lineas) if l.startswith("COSTO_REABRIR = float(")]
assert len(i_var) == 1, f"ancla COSTO_REABRIR: {len(i_var)} coincidencias (se esperaba 1)"
ancla = "            self.rewards.reabrir_pinza = RewTerm(func=reabrir_pinza, weight=-COSTO_REABRIR)"
i_blk = [i for i, l in enumerate(lineas) if l == ancla]
assert len(i_blk) == 1, f"ancla reabrir_pinza: {len(i_blk)} coincidencias (se esperaba 1)"
assert i_var[0] < i_blk[0], "orden inesperado"

bloque = [
    "        if COSTO_CAMBIO_PINZA > 0:  # 16-dic: costo por cambio brusco de la orden de la pinza (cierra-abre repetido)",
    "            from xarm6_tasks.traspaso_pinza3 import cambio_accion_pinza",
    "            self.rewards.cambio_accion_pinza = RewTerm(func=cambio_accion_pinza, weight=-COSTO_CAMBIO_PINZA)",
]
var = "COSTO_CAMBIO_PINZA = float(_os.environ.get('XARM_COSTO_CAMBIO_PINZA', '0'))  # 16-dic: peso del costo (accion pinza - anterior)^2 (PROVISIONAL, a calibrar); 0 = apagado"

lineas[i_blk[0] + 1:i_blk[0] + 1] = bloque
lineas[i_var[0] + 1:i_var[0] + 1] = [var]

resp = ruta + ".pre_cambio_pinza16dic"
if not os.path.exists(resp):
    shutil.copy2(ruta, resp)
    print(f"[P] respaldo: {resp}")
open(ruta, "w", encoding="utf-8").write("\n".join(lineas))
print("[P] parche aplicado: 1 variable + 3 lineas en __post_init__ (apagado salvo XARM_COSTO_CAMBIO_PINZA>0)")
