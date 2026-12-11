import os
import re
import shutil

ruta = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
src = open(ruta).read()
shutil.copy(ruta, ruta + ".pre_peaje")

ancla = "from xarm6_tasks.accion_suave_cfg import JointPositionEMAActionCfg  # EMA (config separada)\n"
assert src.count(ancla) == 1, "ancla de imports no encontrada exactamente una vez"
src = src.replace(
    ancla,
    ancla
    + "from isaaclab.managers import CurriculumTermCfg as CurrTerm  # 23-nov\n"
    + "from xarm6_tasks.curriculos_pinza3 import rampa_peso_recompensa  # 23-nov\n",
)

ms = list(re.finditer(r"^(?P<ind>[ \t]*)self\.rewards\.giro_muneca = RewTerm\(.*$", src, re.M))
assert len(ms) == 1, f"giro_muneca encontrado {len(ms)} veces"
m = ms[0]
ind = m.group("ind")
nuevo = (
    f"{ind}# 23-nov: peaje por camino recorrido (L1) en joint4/joint6; el peso sube con la rampa de abajo (reemplaza giro_muneca: joint_vel_l2, -0.01)\n"
    f'{ind}self.rewards.muneca_camino = RewTerm(func=mdp.joint_vel_l1, weight=-0.05, params={{"asset_cfg": SceneEntityCfg("robot", joint_names=["joint4", "joint6"])}})\n'
    f'{ind}self.curriculum.muneca_rampa = CurrTerm(func=rampa_peso_recompensa, params={{"term_name": "muneca_camino", "peso_ini": -0.05, "peso_fin": -1.0, "paso_ini": 0, "paso_fin": 9600}})'
)
src = src[: m.start()] + nuevo + src[m.end():]
open(ruta, "w").write(src)
print("parche aplicado; copia: lift_pinza3_cfg.py.pre_peaje")
