import ast, shutil
ruta = "/home/alejandr05/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py"
shutil.copy(ruta, ruta + ".pre_accion")
lineas = open(ruta).read().split("\n")

def idx_unico(prefijo):
    ids = [i for i, l in enumerate(lineas) if l.lstrip().startswith(prefijo)]
    assert len(ids) == 1, f"{prefijo}: {len(ids)} coincidencias"
    return ids[0]

i_rew = idx_unico("self.rewards.muneca_camino = ")
i_cur = idx_unico("self.curriculum.muneca_rampa = ")
i_imp = idx_unico("from xarm6_tasks.recompensas_pinza3 import ee_a_punto_agarre")
sangria = " " * 8
lineas[i_rew] = (sangria + 'self.rewards.muneca_camino = RewTerm(func=accion_muneca_l1, weight=-0.5, params={})'
                 '  # 23-nov: camino medido con la accion (joint_vel era ciego ~1/40)')
lineas[i_cur] = (sangria + 'self.curriculum.muneca_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_camino", '
                 '"peso_ini": -0.5, "peso_fin": -6.0, "paso_ini": 0, "paso_fin": 7200})'
                 '  # 4a rampa (23-nov): -0,5 -> -6,0 en 300 it, sobre accion_muneca_l1')
lineas.insert(i_imp + 1, "from xarm6_tasks.recompensas_pinza3 import accion_muneca_l1  # 23-nov")
texto = "\n".join(lineas)
ast.parse(texto)
open(ruta, "w").write(texto)
ast.parse(open(ruta.replace("lift_pinza3_cfg", "recompensas_pinza3")).read())
print("parche aplicado; copia:", ruta + ".pre_accion")
