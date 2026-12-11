"""27-nov: sigma de exploracion por dimension de uno o varios checkpoints (rutas relativas a la carpeta de logs)."""
import os, sys
import torch

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
NOMBRES = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "pinza"]
for rel in sys.argv[1:]:
    ck = torch.load(os.path.join(BASE, rel), map_location="cpu", weights_only=False)
    sd = ck["actor_state_dict"]
    for k, v in sd.items():
        if "std" in k.lower() or "noise" in k.lower():
            x = v.exp() if "log" in k.lower() else v
            vals = [float(a) for a in x.flatten()]
            etiq = ", ".join(f"{n} {a:.4f}" for n, a in zip(NOMBRES, vals))
            print(f"[S] {rel} | {k} {tuple(v.shape)} | {etiq}")
