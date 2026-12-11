"""1-dic: lee lr del optimizador y sigma (std) de checkpoints. Solo lectura.
Uso: ./isaaclab.sh -p ~/xarm6_lab/herramientas/checkpoints/ver_lr_std_checkpoint.py <corrida>/<model_N.pt> [...]"""
import os, sys
import torch

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
for mm in sys.argv[1:]:
    ruta = os.path.join(BASE, mm)
    if not os.path.exists(ruta):
        print(f"[L] {mm}: no existe")
        continue
    ck = torch.load(ruta, map_location="cpu", weights_only=False)
    print(f"[L] === {mm} | claves {sorted(ck.keys())} | iter {ck.get('iter')} ===")
    for k, v in ck.items():
        if "optimizer" in k and isinstance(v, dict):
            for i, g in enumerate(v.get("param_groups", [])):
                print(f"[L] {k} grupo {i}: lr {g.get('lr')}")
    for k, v in ck.get("actor_state_dict", {}).items():
        if "std" in k:
            print(f"[L] {k}: {[round(float(x), 4) for x in v.flatten()]}")
