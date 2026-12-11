"""4-dic. Inserta en lift_pinza3_cfg.py los dos RewTerm de la pareja (Equilibrado) justo despues de aumento_incl.
Idempotente. Backup .pre_pareja la primera vez."""
import os
import py_compile
import shutil

RUTA = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
SANGRIA = " " * 8
NUEVAS = [
    SANGRIA + "from xarm6_tasks.recompensas_pinza3 import desplazamiento_antes_agarre, alineacion_lateral_antes_agarre  # 4-dic (pareja)\n",
    SANGRIA + "self.rewards.empuje_tomate = RewTerm(func=desplazamiento_antes_agarre, weight=-1.5, params={\"tol\": 0.005, \"ancho\": 0.02, \"tope\": 3.0})  # 4-dic: costo por mover el tomate antes del primer agarre\n",
    SANGRIA + "self.rewards.alineacion_lateral = RewTerm(func=alineacion_lateral_antes_agarre, weight=2.0, params={\"sigma\": 0.025})  # 4-dic: premio por alinear la punta (y) con el tomate antes del primer agarre\n",
]

with open(RUTA) as f:
    lineas = f.readlines()
if any("desplazamiento_antes_agarre" in l for l in lineas):
    print("[cfg] la pareja ya estaba; no hago nada")
else:
    idx = [i for i, l in enumerate(lineas) if "self.rewards.aumento_incl = RewTerm(" in l]
    assert len(idx) == 1, f"esperaba 1 linea de aumento_incl, encontre {len(idx)}"
    if not os.path.exists(RUTA + ".pre_pareja"):
        shutil.copy(RUTA, RUTA + ".pre_pareja")
        print("[cfg] backup:", RUTA + ".pre_pareja")
    lineas[idx[0] + 1:idx[0] + 1] = NUEVAS
    with open(RUTA, "w") as f:
        f.writelines(lineas)
    print("[cfg] insertadas 3 lineas tras la linea", idx[0] + 1)
py_compile.compile(RUTA, doraise=True)
print("[cfg] compila OK")
