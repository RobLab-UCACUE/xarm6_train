import os, torch
base = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-24_12-19-45")
src, dst = f"{base}/model_7388.pt", f"{base}/model_7388_std.pt"
ck = torch.load(src, map_location="cpu", weights_only=False)
sp = ck["actor_state_dict"]["distribution.std_param"]
print("antes  :", [round(float(x), 4) for x in sp])
assert sp.numel() == 7 and float(sp.min()) > 0 and float(sp.max()) < 1.0, "std_param no parece sigma directa"
sp[0] = 0.15   # solo joint1 (base)
print("despues:", [round(float(x), 4) for x in sp])
torch.save(ck, dst)
print("guardado:", dst)
