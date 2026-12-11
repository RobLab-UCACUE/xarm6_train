import os, torch
base = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-24_12-19-45")
src, dst = f"{base}/model_7388.pt", f"{base}/model_7388_lr.pt"
ck = torch.load(src, map_location="cpu", weights_only=False)
sp = ck["actor_state_dict"]["distribution.std_param"]
assert sp.numel() == 7 and float(sp.min()) > 0 and float(sp.max()) < 1.0, "std_param no parece sigma directa"
print("sigma antes  :", [round(float(x), 4) for x in sp])
sp[0] = 0.15
print("sigma despues:", [round(float(x), 4) for x in sp])
for g in ck["optimizer_state_dict"]["param_groups"]:
    print("lr optimizador antes:", g["lr"])
    g["lr"] = 5.0e-5
    print("lr optimizador despues:", g["lr"])
torch.save(ck, dst)
print("guardado:", dst)
