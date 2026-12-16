"""16-dic: lectura del archivo de estados de traspaso (solo imprime, no usa Isaac Sim ni modifica nada).
Uso: ~/IsaacLab/isaaclab.sh -p ~/xarm6_lab/herramientas/estados/ver_estados.py <archivo.pt>
Comprueba: (1) simetria de la posicion inicial del tomate (angulo, radio), (2) que joint1 y la posicion del tomate en el traspaso
sean coherentes con el angulo inicial, (3) valores ABSOLUTOS de placa y dedos (el rango 0,000 del diagnostico era sospechoso),
(4) velocidad por articulacion. Etiqueta [V]."""
import sys
import torch

d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
n = len(d["paso"])
print(f"[V] estados: {n} | claves: {sorted(k for k in d.keys())}")
names = d.get("joint_names")


def pct(x, f="{:.3f}"):
    x = x.float()
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return "sin datos"
    q = torch.quantile(x, torch.tensor([0.1, 0.5, 0.9]))
    return " | ".join(f"{k} {f.format(float(v))}" for k, v in zip(("p10", "mediana", "p90"), q))


ang = d["ang"]
print(f"[V] angulo inicial del tomate (deg): {pct(ang)} | media {float(ang.mean()):+.1f} | ang>0: {int((ang > 0).sum())} | ang<0: {int((ang < 0).sum())}")
print(f"[V] radio inicial r0 (cm): {pct(d['r0'])}")
bins = torch.linspace(-85, 85, 7)
cuentas = [int(((ang >= bins[i]) & (ang < bins[i + 1] + (1e-6 if i == 5 else 0))).sum()) for i in range(6)]
print(f"[V] histograma del angulo inicial en 6 tramos iguales de -85 a +85 grados: {cuentas} (uniforme esperado: ~{n / 6:.0f} cada uno)")
j1 = torch.rad2deg(d["joint_pos"][:, 0])
print(f"[V] joint1 en el traspaso (deg): {pct(j1)}")
print(f"[V] joint1 menos angulo inicial (deg): {pct(j1 - ang)}")
xy = d["tomate_pos_local"][:, :2]
angt = torch.rad2deg(torch.atan2(xy[:, 1], xy[:, 0]))
print(f"[V] angulo del tomate en el traspaso (deg): {pct(angt)} | menos angulo inicial: {pct(angt - ang)}")
print(f"[V] radio del tomate en el traspaso (cm): {pct(torch.linalg.norm(xy, dim=1) * 100)}")
if names is not None and len(names) == d["joint_pos"].shape[1]:
    ip = names.index("placa_joint")
    idd = [names.index(k) for k in names if k.startswith("dedo")]
    print(f"[V] placa en el traspaso (mm): {pct(d['joint_pos'][:, ip] * 1000)}")
    for k in idd:
        print(f"[V] {names[k]} (rad): {pct(d['joint_pos'][:, k])}")
    print("[V] |velocidad| mediana por articulacion (rad/s o m/s): " + " | ".join(f"{nm} {float(d['joint_vel'][:, i].abs().median()):.3f}" for i, nm in enumerate(names)))
else:
    print("[V] sin nombres de articulaciones coherentes: no se imprimen placa ni dedos")
print(f"[V] BANDA {int(d['banda'].sum())} | MESA {int((~d['banda']).sum())}")
