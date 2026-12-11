"""2-dic: SOLO LECTURA. Comprueba que escalar x[:,20:23] (object_position) por f y dividir esas columnas de la primera capa por f
no cambia la salida del actor ni del critico. No guarda nada.
Uso: ~/IsaacLab/isaaclab.sh -p ~/xarm6_lab/herramientas/checkpoints/verificar_escala_obs.py <corrida>/<model_N.pt> [factor=10]"""
import os, re, sys, torch
import torch.nn.functional as F

base = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
ruta = os.path.join(base, sys.argv[1])
f = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
C0, C1 = 20, 23
ck = torch.load(ruta, map_location="cpu", weights_only=False)


def capas(sd):
    idx = sorted(int(m.group(1)) for k in sd for m in [re.match(r"^mlp\.(\d+)\.weight$", k)] if m)
    return [(sd["mlp.%d.weight" % i], sd["mlp.%d.bias" % i]) for i in idx]


def fwd(L, x):
    h = x
    for j, (W, b) in enumerate(L):
        h = h @ W.T + b
        if j < len(L) - 1:
            h = F.elu(h)
    return h


for nombre in ("actor_state_dict", "critic_state_dict"):
    sd = ck[nombre]
    print("[V] ===", nombre, "===")
    print("[V] claves 2-D:", {k: tuple(v.shape) for k, v in sd.items() if v.ndim == 2})
    L = capas(sd)
    if not L:
        print("[V] no hay claves mlp.N.weight: no se puede comprobar", nombre)
        continue
    W0 = L[0][0]
    print("[V] primera capa:", tuple(W0.shape), "| entradas:", W0.shape[1])
    if W0.shape[1] != 37:
        print("[V] ATENCION: la entrada no es de 37, no coincide con el orden esperado")
        continue
    torch.manual_seed(0)
    x = torch.randn(4096, 37)
    x2 = x.clone()
    x2[:, C0:C1] *= f
    W2 = W0.clone()
    W2[:, C0:C1] /= f
    L2 = [(W2, L[0][1])] + L[1:]
    o1, o2 = fwd(L, x), fwd(L2, x2)
    print("[V] diferencia maxima de salida (escalado vs original): %.3e | salida tipica |o| %.3f" % (float((o1 - o2).abs().max()), float(o1.abs().mean())))
    print("[V] |W| medio columnas 20,21,22: %s | resto: %.4f" % (
        [round(float(W0[:, c].abs().mean()), 4) for c in range(C0, C1)],
        float(torch.cat([W0[:, :C0], W0[:, C1:]], dim=1).abs().mean())))

opt = ck["optimizer_state_dict"]
print("[V] === optimizador ===")
print("[V] grupos:", len(opt["param_groups"]), "| params en grupo 0:", len(opt["param_groups"][0]["params"]))
for i, st in opt["state"].items():
    ea = st.get("exp_avg")
    if ea is not None and ea.ndim == 2 and ea.shape[1] == 37:
        sq = st["exp_avg_sq"].sqrt()
        print("[V] estado param %s: forma %s | sqrt(exp_avg_sq) medio cols 20-22: %.3e | resto: %.3e" % (
            i, tuple(ea.shape), float(sq[:, C0:C1].mean()), float(torch.cat([sq[:, :C0], sq[:, C1:]], dim=1).mean())))
print("[V] === fin ===")
