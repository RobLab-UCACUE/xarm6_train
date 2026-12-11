import torch
ck = torch.load("/home/alejandr05/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-23_12-04-15/model_6190.pt", map_location="cpu", weights_only=False)
sd = ck["actor_state_dict"]
print("[S] claves del actor:", list(sd.keys()))
for k, v in sd.items():
    if "std" in k.lower() or "noise" in k.lower():
        x = v.exp() if "log" in k.lower() else v
        print("[S]", k, tuple(v.shape), [round(float(a), 5) for a in x.flatten()])
