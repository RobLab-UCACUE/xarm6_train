import torch
d = "/home/alejandr05/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-23_12-24-54/"
ck = torch.load(d + "model_6789.pt", map_location="cpu", weights_only=False)
p = ck["actor_state_dict"]["distribution.std_param"]
print("[S] antes:  ", [round(float(a), 5) for a in p])
p[:6] = 0.03
print("[S] despues:", [round(float(a), 5) for a in p])
torch.save(ck, d + "model_6789_std.pt")
print("[S] guardado:", d + "model_6789_std.pt")
