import os
import re
import shutil

ruta = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
copia = ruta + ".pre_rampa8"
assert not os.path.exists(copia), "ya existe .pre_rampa8: no sobrescribo"
src = open(ruta).read()

a1 = "RewTerm(func=mdp.joint_vel_l1, weight=-1.0,"
n1 = "RewTerm(func=mdp.joint_vel_l1, weight=-3.0,"
assert src.count(a1) == 1, f"a1 encontrado {src.count(a1)} veces"

ms = list(re.finditer(r"^(?P<ind>[ \t]*)self\.curriculum\.muneca_rampa = .*$", src, re.M))
assert len(ms) == 1, f"muneca_rampa encontrado {len(ms)} veces"
m = ms[0]
nuevo = (
    f'{m.group("ind")}self.curriculum.muneca_rampa = CurrTerm(func=rampa_peso_recompensa, params={{"term_name": "muneca_camino", '
    f'"peso_ini": -3.0, "peso_fin": -8.0, "paso_ini": 0, "paso_fin": 7200}})  '
    f"# 3a rampa (23-nov): -3,0 -> -8,0 en 300 it (la 2a, -1,0 -> -3,0, esta en .pre_rampa8)"
)

shutil.copy(ruta, copia)
src = src.replace(a1, n1)
m = list(re.finditer(r"^(?P<ind>[ \t]*)self\.curriculum\.muneca_rampa = .*$", src, re.M))[0]
src = src[: m.start()] + nuevo + src[m.end():]
open(ruta, "w").write(src)
print("parche aplicado; copia: lift_pinza3_cfg.py.pre_rampa8")
