"""3-dic: crea <model_N>_ee3.pt a partir de un checkpoint de 37 entradas, sin tocar el original.
Anade 3 columnas de CEROS al final de la primera capa de actor y critico (256x37 -> 256x40) y amplia con ceros
exp_avg y exp_avg_sq de Adam de esas dos capas. La politica queda funcionalmente igual (las entradas nuevas no
influyen hasta que PPO mueva sus pesos). Debe usarse con el ObsTerm objeto_menos_punta como ULTIMO termino
(columnas 37-39). Comprueba el resultado.
Uso: ~/IsaacLab/isaaclab.sh -p ~/xarm6_lab/ampliar_checkpoint_obs.py <corrida>/<model_N.pt>"""
import copy, hashlib, os, re, sys, torch
import torch.nn.functional as F

if len(sys.argv) != 2:
    sys.exit("Uso: ampliar_checkpoint_obs.py <corrida>/<model_N.pt>")
base = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
src = os.path.join(base, sys.argv[1])
dst = src[:-3] + "_ee3.pt"
N0, NN = 37, 3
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


def con_ceros(v):
    return torch.cat([v, torch.zeros(v.shape[0], NN, dtype=v.dtype, device=v.device)], 1)


h0 = sha(src)
orig = torch.load(src, map_location="cpu", weights_only=False)
ck = copy.deepcopy(orig)
for nombre in ("actor_state_dict", "critic_state_dict"):
    W = ck[nombre]["mlp.0.weight"]
    assert W.ndim == 2 and W.shape[1] == N0, nombre + ": la primera capa no tiene %d entradas" % N0
    ck[nombre]["mlp.0.weight"] = con_ceros(W)
n_opt = 0
for i, st in ck["optimizer_state_dict"]["state"].items():
    ea = st.get("exp_avg")
    if ea is not None and ea.ndim == 2 and ea.shape == (256, N0):
        st["exp_avg"] = con_ceros(st["exp_avg"])
        st["exp_avg_sq"] = con_ceros(st["exp_avg_sq"])
        n_opt += 1
assert n_opt == 2, "se esperaban 2 estados de Adam (256,%d), hay %d" % (N0, n_opt)
torch.save(ck, dst)
print("[X] guardado:", dst)
print("[X] original intacto (sha256 igual):", sha(src) == h0)

new = torch.load(dst, map_location="cpu", weights_only=False)
cambios = []
for nombre in ("actor_state_dict", "critic_state_dict"):
    for k, v in orig[nombre].items():
        w = new[nombre][k]
        if k == "mlp.0.weight":
            ok = tuple(w.shape) == (v.shape[0], N0 + NN) and torch.equal(w[:, :N0], v) and bool((w[:, N0:] == 0).all())
            cambios.append("%s/%s: forma %s -> %s; columnas 0-36 iguales y 37-39 en cero: %s" % (nombre, k, tuple(v.shape), tuple(w.shape), ok))
        elif not torch.equal(v, w):
            cambios.append("%s/%s CAMBIO INESPERADO" % (nombre, k))
for i, st in orig["optimizer_state_dict"]["state"].items():
    for kk, v in st.items():
        w = new["optimizer_state_dict"]["state"][i][kk]
        if torch.is_tensor(v) and v.shape != w.shape:
            ok = torch.equal(w[:, :N0], v) and bool((w[:, N0:] == 0).all())
            cambios.append("optimizador %s/%s: %s -> %s; original conservado y ceros nuevos: %s" % (i, kk, tuple(v.shape), tuple(w.shape), ok))
        elif torch.is_tensor(v) and not torch.equal(v, w):
            cambios.append("optimizador %s/%s CAMBIO INESPERADO" % (i, kk))
print("[X] tensores distintos entre original y copia (%d):" % len(cambios))
for c in cambios:
    print("[X]   ", c)
for k in orig:
    if k not in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict"):
        print("[X] clave %s igual: %s" % (k, orig[k] == new[k] if not torch.is_tensor(orig[k]) else torch.equal(orig[k], new[k])))
print("[X] param_groups del optimizador iguales:", orig["optimizer_state_dict"]["param_groups"] == new["optimizer_state_dict"]["param_groups"])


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
x = torch.randn(4096, N0)
x2 = torch.cat([x, torch.randn(4096, NN) * 5.0], 1)  # entradas nuevas arbitrarias (hasta +-5 sigma)
for nombre in ("actor_state_dict", "critic_state_dict"):
    o1 = fwd(capas(orig[nombre]), x)
    o2 = fwd(capas(new[nombre]), x2)
    print("[X] %s: diferencia maxima %.3e (salida tipica %.3f)" % (nombre, float((o1 - o2).abs().max()), float(o1.abs().mean())))
print("[X] === fin ===")
