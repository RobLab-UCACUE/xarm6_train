"""2-dic: crea <model_N>_escala<f>.pt a partir de un checkpoint, sin tocar el original.
Cambia SOLO las columnas 20:23 (object_position) de la primera capa de actor y critico (/f) y las mismas columnas del
estado de Adam (exp_avg *f, exp_avg_sq *f^2). Debe usarse con ObsTerm scale=f en object_position. Comprueba el resultado.
Uso: ~/IsaacLab/isaaclab.sh -p ~/xarm6_lab/herramientas/checkpoints/escalar_checkpoint_obs.py <corrida>/<model_N.pt> <factor>"""
import copy, hashlib, os, re, sys, torch
import torch.nn.functional as F

if len(sys.argv) != 3:
    sys.exit("Uso: escalar_checkpoint_obs.py <corrida>/<model_N.pt> <factor>")
base = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
src = os.path.join(base, sys.argv[1])
f = float(sys.argv[2])
assert f > 1.0, "factor debe ser > 1"
dst = src[:-3] + "_escala%g.pt" % f
C0, C1 = 20, 23
if not os.path.exists(src):
    sys.exit("No existe: " + src)
if os.path.exists(dst):
    sys.exit("Ya existe (no se sobrescribe): " + dst)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


h0 = sha(src)
orig = torch.load(src, map_location="cpu", weights_only=False)
ck = copy.deepcopy(orig)
for nombre in ("actor_state_dict", "critic_state_dict"):
    W = ck[nombre]["mlp.0.weight"]
    assert W.ndim == 2 and W.shape[1] == 37, nombre + ": la primera capa no tiene 37 entradas"
    W[:, C0:C1] /= f
n_opt = 0
for i, st in ck["optimizer_state_dict"]["state"].items():
    ea = st.get("exp_avg")
    if ea is not None and ea.ndim == 2 and ea.shape == (256, 37):
        st["exp_avg"][:, C0:C1] *= f
        st["exp_avg_sq"][:, C0:C1] *= f * f
        n_opt += 1
assert n_opt == 2, "se esperaban 2 estados de Adam (256,37), hay %d" % n_opt
torch.save(ck, dst)
print("[E] guardado:", dst)

# 1) el original no cambio
print("[E] original intacto (sha256 igual):", sha(src) == h0)

# 2) que cambio entre original y copia
new = torch.load(dst, map_location="cpu", weights_only=False)
cambios = []
for nombre in ("actor_state_dict", "critic_state_dict"):
    for k, v in orig[nombre].items():
        w = new[nombre][k]
        if not torch.equal(v, w):
            if k == "mlp.0.weight":
                fuera = torch.cat([v[:, :C0], v[:, C1:]], 1).equal(torch.cat([w[:, :C0], w[:, C1:]], 1))
                dentro = torch.allclose(v[:, C0:C1] / f, w[:, C0:C1], rtol=1e-6, atol=0)
                cambios.append("%s/%s (columnas fuera de 20-22 iguales: %s; 20-22 = original/f: %s)" % (nombre, k, fuera, dentro))
            else:
                cambios.append("%s/%s CAMBIO INESPERADO" % (nombre, k))
for i, st in orig["optimizer_state_dict"]["state"].items():
    for kk, v in st.items():
        if torch.is_tensor(v) and not torch.equal(v, new["optimizer_state_dict"]["state"][i][kk]):
            cambios.append("optimizador %s/%s" % (i, kk))
print("[E] tensores distintos entre original y copia (%d):" % len(cambios))
for c in cambios:
    print("[E]   ", c)
for k in orig:
    if k not in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
        print("[E] clave %s igual: %s" % (k, orig[k] == new[k] if not torch.is_tensor(orig[k]) else torch.equal(orig[k], new[k])))
print("[E] param_groups del optimizador iguales:", orig["optimizer_state_dict"]["param_groups"] == new["optimizer_state_dict"]["param_groups"])


# 3) equivalencia funcional con la entrada escalada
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


torch.manual_seed(1)
x = torch.randn(4096, 37)
x2 = x.clone()
x2[:, C0:C1] *= f
for nombre in ("actor_state_dict", "critic_state_dict"):
    o1 = fwd(capas(orig[nombre]), x)
    o2 = fwd(capas(new[nombre]), x2)
    print("[E] %s: diferencia maxima %.3e (salida tipica %.3f)" % (nombre, float((o1 - o2).abs().max()), float(o1.abs().mean())))
print("[E] === fin ===")
