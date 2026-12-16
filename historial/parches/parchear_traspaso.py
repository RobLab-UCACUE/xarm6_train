# -*- coding: utf-8 -*-
"""16-dic: conecta el traspaso (traspaso_pinza3.py) a lift_pinza3_cfg.py, apagado por defecto.

Uso:  python3 parchear_traspaso.py [ruta_cfg]
Hace copia .pre_traspaso16dic (solo si no existe), verifica anclas, y es idempotente (si ya esta parchado, no toca nada).
Activar:  XARM_TRASPASO=1  (y opcional XARM_TRASPASO_BONO=<premio total>, por defecto 50 = PROVISIONAL)
"""
import os
import shutil
import sys

ruta = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
txt = open(ruta, encoding="utf-8").read()

if "XARM_TRASPASO" in txt:
    print("[P] ya estaba parchado; no se cambia nada")
    sys.exit(0)

lineas = txt.split("\n")

# 1) variables de entorno: despues de la linea de ALTURAS
i_alt = [i for i, l in enumerate(lineas) if l.startswith("ALTURAS = _os.environ.get('XARM_ALTURAS'")]
assert len(i_alt) == 1, f"ancla ALTURAS: {len(i_alt)} coincidencias (se esperaba 1)"
nuevas_vars = [
    "TRASPASO = _os.environ.get('XARM_TRASPASO', '0') == '1'  # 16-dic: el traspaso verificado (tomate en pinza, alto, punta quieta) termina el episodio con exito; 0 = apagado",
    "TRASPASO_BONO = float(_os.environ.get('XARM_TRASPASO_BONO', '50'))  # 16-dic: premio total de una sola vez al traspaso (PROVISIONAL, a calibrar)",
]

# 2) bloque en __post_init__: antes del comentario del marco del efector
ancla = "        # Marco del efector: punta de la pinza (PROVISIONAL; offset a medir)"
i_ef = [i for i, l in enumerate(lineas) if l == ancla]
assert len(i_ef) == 1, f"ancla marco del efector: {len(i_ef)} coincidencias (se esperaba 1)"
bloque = [
    "        if TRASPASO:  # 16-dic: traspaso como fin de episodio. time_out=True => no cuenta como fallo (terminacion -10 solo castiga las no-time_out)",
    "            from xarm6_tasks.traspaso_pinza3 import traspaso_listo, premio_traspaso",
    "            self.terminations.traspaso_listo = DoneTerm(func=traspaso_listo, time_out=True)",
    "            self.rewards.premio_traspaso = RewTerm(func=premio_traspaso, weight=TRASPASO_BONO)",
    "",
]

# aplicar de abajo hacia arriba para no mover los indices
lineas[i_ef[0]:i_ef[0]] = bloque
lineas[i_alt[0] + 1:i_alt[0] + 1] = nuevas_vars

resp = ruta + ".pre_traspaso16dic"
if not os.path.exists(resp):
    shutil.copy2(ruta, resp)
    print(f"[P] respaldo: {resp}")
open(ruta, "w", encoding="utf-8").write("\n".join(lineas))
print("[P] parche aplicado: 2 variables + 4 lineas en __post_init__ (apagado salvo XARM_TRASPASO=1)")
