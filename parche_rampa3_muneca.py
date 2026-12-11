import os
import shutil

ruta = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
copia = ruta + ".pre_rampa3"
assert not os.path.exists(copia), "ya existe .pre_rampa3: no sobrescribo"
src = open(ruta).read()

a1 = "RewTerm(func=mdp.joint_vel_l1, weight=-0.05,"
n1 = "RewTerm(func=mdp.joint_vel_l1, weight=-1.0,"
a2 = '"peso_ini": -0.05, "peso_fin": -1.0, "paso_ini": 0, "paso_fin": 9600})'
n2 = '"peso_ini": -1.0, "peso_fin": -3.0, "paso_ini": 0, "paso_fin": 7200})  # 2a rampa (23-nov): -1,0 -> -3,0 en 300 it; la 1a (-0,05 -> -1,0, 9600 pasos) esta en .pre_rampa3'
assert src.count(a1) == 1, f"a1 encontrado {src.count(a1)} veces"
assert src.count(a2) == 1, f"a2 encontrado {src.count(a2)} veces"

shutil.copy(ruta, copia)
open(ruta, "w").write(src.replace(a1, n1).replace(a2, n2))
print("parche aplicado; copia: lift_pinza3_cfg.py.pre_rampa3")
