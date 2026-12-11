import ast, shutil
base = "/home/alejandr05/xarm6_lab/"
rec = base + "xarm6_tasks/recompensas_pinza3.py"
cfg = base + "xarm6_tasks/lift_pinza3_cfg.py"
tab = base + "tabla_resultados_entrenamiento.sh"
for r in (rec, cfg, tab):
    shutil.copy(r, r + ".pre_carga")

t = open(rec).read()
if "def accion_muneca_en_pinza" not in t:
    t += '''

def accion_muneca_en_pinza(
    env,
    cols=(3, 5),
    max_dist: float = 0.04,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Camino de joint4+joint6 (sum |accion|) SOLO mientras el tomate va sujeto:
    placa cerrada (0..1) y punta a menos de max_dist del tomate. La aproximacion queda libre."""
    a = _tensor(env.action_manager.action)[:, list(cols)]
    cerca = (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist).float()
    return torch.sum(torch.abs(a), dim=1) * _cierre(env, robot_cfg) * cerca
'''
ast.parse(t); open(rec, "w").write(t)

L = open(cfg).read().split("\n")
def unico(pref):
    ids = [i for i, l in enumerate(L) if l.lstrip().startswith(pref)]
    assert len(ids) == 1, f"{pref}: {len(ids)}"
    return ids[0]
S = " " * 8
i_imp = unico("from xarm6_tasks.recompensas_pinza3 import accion_muneca_l1")
i_cam = unico("self.rewards.muneca_camino = ")
i_gol = unico("self.rewards.muneca_golpe = ")
i_gcu = unico("self.curriculum.golpe_rampa = ")
L[i_imp] = "from xarm6_tasks.recompensas_pinza3 import accion_muneca_l1, accion_muneca_golpe_l2, accion_muneca_en_pinza  # 23-nov"
L[i_cam] = S + 'self.rewards.muneca_camino = RewTerm(func=accion_muneca_l1, weight=-6.0, params={})  # 23-nov: camino con la accion; peso fijo -6'
L[i_gol] = S + 'self.rewards.muneca_golpe = RewTerm(func=accion_muneca_golpe_l2, weight=-60.0, params={})  # 23-nov: delta de accion; peso fijo -60'
L[i_gcu] = S + 'self.curriculum.golpe_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_golpe", "peso_ini": -60.0, "peso_fin": -60.0, "paso_ini": 0, "paso_fin": 7200})  # fija en -60 (la 5a rampa ya termino)'
L[i_gcu + 1:i_gcu + 1] = [
 S + 'self.rewards.muneca_carga = RewTerm(func=accion_muneca_en_pinza, weight=-2.0, params={})  # 23-nov: camino de muneca SOLO con el tomate en la pinza',
 S + 'self.curriculum.carga_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_carga", "peso_ini": -2.0, "peso_fin": -12.0, "paso_ini": 0, "paso_fin": 7200})  # 6a rampa: -2 -> -12 en 300 it',
]
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)

s = open(tab).read()
assert s.count("golpe_rampa giro_muneca") == 1
s = s.replace("golpe_rampa giro_muneca", "golpe_rampa muneca_carga carga_rampa giro_muneca")
open(tab, "w").write(s)
print("parche aplicado; copias .pre_carga")
