import ast, shutil
base = "/home/alejandr05/xarm6_lab/"
rec = base + "xarm6_tasks/recompensas_pinza3.py"
cfg = base + "xarm6_tasks/lift_pinza3_cfg.py"
tab = base + "tabla_resultados_entrenamiento.sh"
for r in (rec, cfg, tab):
    shutil.copy(r, r + ".pre_golpe")

# 1) funcion nueva (idempotente)
t = open(rec).read()
if "def accion_muneca_golpe_l2" not in t:
    t += '''

def accion_muneca_golpe_l2(env, cols=(3, 5)) -> torch.Tensor:
    """Suma (a_t - a_{t-1})^2 de joint4 y joint6: castiga cambios bruscos de la orden (el 'golpe'),
    no el giro lento. Con accion relativa la accion es velocidad, asi que esto es aceleracion."""
    a = _tensor(env.action_manager.action)[:, list(cols)]
    p = _tensor(env.action_manager.prev_action)[:, list(cols)]
    return torch.sum(torch.square(a - p), dim=1)
'''
ast.parse(t); open(rec, "w").write(t)

# 2) cfg
L = open(cfg).read().split("\n")
def unico(pref):
    ids = [i for i, l in enumerate(L) if l.lstrip().startswith(pref)]
    assert len(ids) == 1, f"{pref}: {len(ids)}"
    return ids[0]
i_imp = unico("from xarm6_tasks.recompensas_pinza3 import accion_muneca_l1")
i_cur = unico("self.curriculum.muneca_rampa = ")
S = " " * 8
L[i_imp] = "from xarm6_tasks.recompensas_pinza3 import accion_muneca_l1, accion_muneca_golpe_l2  # 23-nov"
L[i_cur:i_cur + 1] = [
 S + 'self.curriculum.muneca_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_camino", "peso_ini": -6.0, "peso_fin": -6.0, "paso_ini": 0, "paso_fin": 7200})  # peso fijo -6 (23-nov, tras 4a rampa)',
 S + 'self.rewards.muneca_golpe = RewTerm(func=accion_muneca_golpe_l2, weight=-10.0, params={})  # 23-nov: castiga el golpe (delta de accion)',
 S + 'self.curriculum.golpe_rampa = CurrTerm(func=rampa_peso_recompensa, params={"term_name": "muneca_golpe", "peso_ini": -10.0, "peso_fin": -60.0, "paso_ini": 0, "paso_fin": 7200})  # 5a rampa: -10 -> -60 en 300 it',
]
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)

# 3) tabla
s = open(tab).read()
assert s.count("muneca_rampa giro_muneca") == 1
s = s.replace("muneca_rampa giro_muneca", "muneca_rampa muneca_golpe golpe_rampa giro_muneca")
open(tab, "w").write(s)
print("parche aplicado; copias .pre_golpe")
