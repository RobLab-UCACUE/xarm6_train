import torch, ast, shutil
d = "/home/alejandr05/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-23_12-04-15/"
ck = torch.load(d + "model_6190.pt", map_location="cpu", weights_only=False)
p = ck["actor_state_dict"]["distribution.std_param"]
print("[S] antes:  ", [round(float(a), 5) for a in p])
p[:6] = 0.03
print("[S] despues:", [round(float(a), 5) for a in p])
torch.save(ck, d + "model_6190_std.pt")
print("[S] guardado:", d + "model_6190_std.pt")

cfg = "/home/alejandr05/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py"
shutil.copy(cfg, cfg + ".pre_std")
L = open(cfg).read().split("\n")
def unico(pref):
    ids = [i for i, l in enumerate(L) if l.lstrip().startswith(pref)]
    assert len(ids) == 1, f"{pref}: {len(ids)}"
    return ids[0]
i1 = unico("self.rewards.muneca_ascenso = ")
i2 = unico("self.curriculum.ascenso_rampa = ")
assert L[i1].count("weight=-5.0") == 1
assert L[i2].count('"peso_ini": -5.0') == 1
L[i1] = L[i1].replace("weight=-5.0", "weight=-25.0")
L[i2] = L[i2].replace('"peso_ini": -5.0', '"peso_ini": -25.0')
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)
print("[S] cfg: ascenso fijo en -25 (copia .pre_std)")
