# -*- coding: utf-8 -*-
"""16-dic: conecta el costo por reabrir la pinza (traspaso_pinza3.reabrir_pinza) a lift_pinza3_cfg.py, apagado por defecto.
Uso:  python3 parchear_reabrir.py [ruta_cfg]
Copia .pre_reabrir16dic (solo si no existe), verifica anclas, idempotente. Activar:  XARM_COSTO_REABRIR=<costo por reapertura> (ej. 2)
"""
import os
import shutil
import sys

ruta = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
txt = open(ruta, encoding="utf-8").read()
if "XARM_COSTO_REABRIR" in txt:
    print("[P] ya estaba parchado; no se cambia nada")
    sys.exit(0)

lineas = txt.split("\n")
i_var = [i for i, l in enumerate(lineas) if l.startswith("TRASPASO_BONO = float(")]
assert len(i_var) == 1, f"ancla TRASPASO_BONO: {len(i_var)} coincidencias (se esperaba 1)"
ancla = "            self.rewards.premio_traspaso = RewTerm(func=premio_traspaso, weight=TRASPASO_BONO)"
i_blk = [i for i, l in enumerate(lineas) if l == ancla]
assert len(i_blk) == 1, f"ancla premio_traspaso: {len(i_blk)} coincidencias (se esperaba 1)"
assert i_var[0] < i_blk[0], "orden inesperado"

bloque = [
    "        if COSTO_REABRIR > 0:  # 16-dic: costo por cada vez que la pinza vuelve a abrirse antes del traspaso (cierra-abre-cierra)",
    "            from xarm6_tasks.traspaso_pinza3 import reabrir_pinza",
    "            self.rewards.reabrir_pinza = RewTerm(func=reabrir_pinza, weight=-COSTO_REABRIR)",
]
var = "COSTO_REABRIR = float(_os.environ.get('XARM_COSTO_REABRIR', '0'))  # 16-dic: costo por reapertura de la pinza antes del traspaso (PROVISIONAL, a calibrar); 0 = apagado"

lineas[i_blk[0] + 1:i_blk[0] + 1] = bloque
lineas[i_var[0] + 1:i_var[0] + 1] = [var]

resp = ruta + ".pre_reabrir16dic"
if not os.path.exists(resp):
    shutil.copy2(ruta, resp)
    print(f"[P] respaldo: {resp}")
open(ruta, "w", encoding="utf-8").write("\n".join(lineas))
print("[P] parche aplicado: 1 variable + 3 lineas en __post_init__ (apagado salvo XARM_COSTO_REABRIR>0)")
