"""1-dic: copia de model_7388.pt con SOLO el lr del optimizador en 5e-5 (sigma intacta). No toca el original."""
import os, torch
base = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-24_12-19-45")
src, dst = f"{base}/model_7388.pt", f"{base}/model_7388_solo_lr.pt"
if os.path.exists(dst):
    raise SystemExit(f"ya existe {dst}; no se sobreescribe")
ck = torch.load(src, map_location="cpu", weights_only=False)
sp = ck["actor_state_dict"]["distribution.std_param"]
print("sigma (sin tocar):", [round(float(x), 4) for x in sp])
for g in ck["optimizer_state_dict"]["param_groups"]:
    print("lr optimizador antes:", g["lr"])
    g["lr"] = 5.0e-5
    print("lr optimizador despues:", g["lr"])
torch.save(ck, dst)
ck2 = torch.load(dst, map_location="cpu", weights_only=False)
print("verificacion lr:", [g["lr"] for g in ck2["optimizer_state_dict"]["param_groups"]])
print("verificacion sigma:", [round(float(x), 4) for x in ck2["actor_state_dict"]["distribution.std_param"]])
print("guardado:", dst)
