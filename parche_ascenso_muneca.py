import ast, shutil
base = "/home/alejandr05/xarm6_lab/"
rec = base + "xarm6_tasks/recompensas_pinza3.py"
cfg = base + "xarm6_tasks/lift_pinza3_cfg.py"
tab = base + "tabla_resultados_entrenamiento.sh"
for r in (rec, cfg, tab):
    shutil.copy(r, r + ".pre_ascenso")

t = open(rec).read()
if "def accion_muneca_en_ascenso" not in t:
    t += '''

def accion_muneca_en_ascenso(
    env,
    z_reposo: float,
    levante: float,
    cols=(3, 5),
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Camino de joint4+joint6 (sum |accion|) ponderado por cuanto ha subido el tomate sujeto
    (altura_en_pinza: 0 en reposo .. 1 a +levante). El giro del agarre casi no cuesta; seguir girando
    mientras sube, si."""
    a = _tensor(env.action_manager.action)[:, list(cols)]
    f = altura_en_pinza(env, z_reposo, levante, max_dist, cierre_min, object_cfg, ee_frame_cfg, robot_cfg)
    return torch.sum(torch.abs(a), dim=1) * f
'''
ast.parse(t); open(rec, "w").write(t)

L = open(cfg).read().split("\n")
def unico(pref):
    ids = [i for i, l in enumerate(L) if l.lstrip().startswith(pref)]
    assert len(ids) == 1, f"{pref}: {len(ids)}"
    return ids[0]
S = " " * 8
i_imp = unico("from xarm6_tasks.recompensas_pinza3 import accion_muneca_l1")
i_car = unico("self.curriculum.carga_rampa = ")
L[i_imp] = "from xarm6_tasks.recompensas_pinza3 import accion_muneca_l1, accion_muneca_golpe_l2, accion_muneca_en_pinza, accion_muneca_en_ascenso  # 23-nov"
L[i_car] = S + 'self.curriculum.carga_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_carga", "peso_ini": -12.0, "peso_fin": -12.0, "paso_ini": 0, "paso_fin": 7200})  # fija en -12 (la 6a rampa ya termino)'
L[i_car + 1:i_car + 1] = [
 S + 'self.rewards.muneca_ascenso = RewTerm(func=accion_muneca_en_ascenso, weight=-5.0, params={"z_reposo": Z_TOMATE_REPOSO, "levante": LEVANTE_MIN})  # 23-nov: giro de muneca mientras el tomate sube',
 S + 'self.curriculum.ascenso_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_ascenso", "peso_ini": -5.0, "peso_fin": -25.0, "paso_ini": 0, "paso_fin": 7200})  # 7a rampa: -5 -> -25 en 300 it',
]
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)

s = open(tab).read()
assert s.count("carga_rampa giro_muneca") == 1
s = s.replace("carga_rampa giro_muneca", "carga_rampa muneca_ascenso ascenso_rampa giro_muneca")
open(tab, "w").write(s)
print("parche aplicado; copias .pre_ascenso")
