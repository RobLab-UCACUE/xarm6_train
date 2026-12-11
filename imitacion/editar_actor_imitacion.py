"""8-dic [E-A]: edita el actor por imitacion de la guia de q1 (opcion A). Entrena el MLP completo con tres terminos de igual peso:
(1) col 0 antes del agarre -> a0_lab (politica + guia), (2) col 0 despues del agarre -> salida original, (3) cols 1..6 -> salida original (ancla).
Validacion: ultima repeticion (semilla mas alta) fuera del entrenamiento. Guarda un checkpoint NUEVO (no sobrescribe). Critic/optimizador/std intactos."""
import argparse, os, copy
import torch
import torch.nn as nn

p = argparse.ArgumentParser()
p.add_argument("--datos", nargs="+", required=True, help="archivos .pt de recoger_datos_guia_q1.py (en ~/xarm6_lab/imitacion)")
p.add_argument("--modelo", required=True, help="<corrida>/<model_N.pt> relativo a logs")
p.add_argument("--salida", required=True, help="nombre del nuevo .pt (en la misma carpeta de la corrida)")
p.add_argument("--epocas", type=int, default=300)
p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--lote", type=int, default=1024)
p.add_argument("--reps_val", type=int, default=1, help="repeticiones finales de CADA archivo reservadas para validar")
p.add_argument("--reps", type=int, default=5, help="repeticiones por archivo (como en la recogida)")
a = p.parse_args()

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
src = os.path.join(BASE, a.modelo)
dst = os.path.join(os.path.dirname(src), a.salida)
if os.path.exists(dst):
    raise SystemExit("Ya existe (no se sobrescribe): " + dst)
torch.manual_seed(0)

ck = torch.load(src, map_location="cpu", weights_only=False)
sd = {k[4:]: v for k, v in ck["actor_state_dict"].items() if k.startswith("mlp.")}
def construir():
    return nn.Sequential(nn.Linear(40, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(), nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 7))
orig = construir(); orig.load_state_dict(sd); orig.eval()
for q in orig.parameters(): q.requires_grad_(False)
net = construir(); net.load_state_dict(sd)

O, L, AN, VAL = [], [], [], []
for f in a.datos:
    d = torch.load(os.path.join(os.path.expanduser("~/xarm6_lab/imitacion"), f), map_location="cpu", weights_only=False)
    n = d["obs"].shape[0]; por_rep = n // a.reps
    idx = torch.arange(n)
    O.append(d["obs"]); L.append(d["a0_lab"]); AN.append(d["antes"])
    VAL.append(idx >= (a.reps - a.reps_val) * por_rep)
O = torch.cat(O); L = torch.cat(L); AN = torch.cat(AN); VAL = torch.cat(VAL)
with torch.no_grad():
    Y = orig(O)                      # salida original (7)
T = Y.clone(); T[:, 0] = torch.where(AN, L, Y[:, 0])   # objetivo: col0 con guia solo antes del agarre
tr = ~VAL; va = VAL
print(f"[E-A] muestras: train {int(tr.sum())} (antes {int((AN & tr).sum())}) | val {int(va.sum())} (antes {int((AN & va).sum())})")

def perdidas(x, y, t, an):
    out = net(x)
    e0 = (out[:, 0] - t[:, 0]) ** 2
    l1 = e0[an].mean() if an.any() else out.sum() * 0
    l2 = e0[~an].mean() if (~an).any() else out.sum() * 0
    l3 = ((out[:, 1:] - y[:, 1:]) ** 2).mean()
    return l1, l2, l3

def informe(nombre, m):
    with torch.no_grad():
        l1, l2, l3 = perdidas(O[m], Y[m], T[m], AN[m])
        base = ((Y[m][:, 0] - T[m][:, 0]) ** 2)[AN[m]].mean()
    print(f"[E-A] {nombre}: MSE q1 antes {float(l1):.4f} (original {float(base):.4f}; R2 {1 - float(l1) / float(base):.2f}) | q1 despues {float(l2):.5f} | otras cols {float(l3):.5f}")

informe("INICIO val ", va); informe("INICIO train", tr)
opt = torch.optim.Adam(net.parameters(), lr=a.lr)
itr = torch.nonzero(tr).squeeze(1)
for ep in range(a.epocas):
    perm = itr[torch.randperm(len(itr))]
    for i in range(0, len(perm), a.lote):
        b = perm[i:i + a.lote]
        l1, l2, l3 = perdidas(O[b], Y[b], T[b], AN[b])
        loss = l1 + l2 + l3
        opt.zero_grad(); loss.backward(); opt.step()
    if (ep + 1) % 50 == 0:
        informe(f"ep {ep + 1} val  ", va); informe(f"ep {ep + 1} train", tr)

net.eval()
with torch.no_grad():
    for k, v in net.state_dict().items():
        ck["actor_state_dict"]["mlp." + k] = v.clone()
    desv = (net(O) - Y).abs().mean(0)
print("[E-A] cambio medio |salida nueva - original| por columna (todas las muestras):", [round(float(x), 4) for x in desv])
torch.save(ck, dst)
print("[E-A] guardado:", dst, "| iter", ck.get("iter"))
