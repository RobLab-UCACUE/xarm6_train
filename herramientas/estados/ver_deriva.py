"""16-dic: ¿cuanto gira joint1 la politica 1 entre el inicio y el traspaso, y cuando? Solo lee el archivo de estados e imprime.
Uso: ~/IsaacLab/isaaclab.sh -p ~/xarm6_lab/herramientas/estados/ver_deriva.py <archivo.pt>   Etiqueta [W]."""
import sys
import torch

d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
ang, paso = d["ang"], d["paso"]
j1 = torch.rad2deg(d["joint_pos"][:, 0])
sh = j1 - ang  # giro de joint1 desde el inicio hasta el traspaso (deg); negativo = hacia -y
n = len(sh)


def fila(nombre, m):
    k = int(m.sum())
    if k == 0:
        print(f"[W] {nombre}: 0 estados")
        return
    x = sh[m]
    q = torch.quantile(x, torch.tensor([0.1, 0.5, 0.9]))
    print(f"[W] {nombre}: n {k} | giro p10 {float(q[0]):+.1f} | mediana {float(q[1]):+.1f} | p90 {float(q[2]):+.1f} | |giro|>20 deg: {int((x.abs() > 20).sum())} ({100 * int((x.abs() > 20).sum()) / k:.0f} %) | >0: {int((x > 0).sum())} <0: {int((x < 0).sum())}")


print(f"[W] giro de joint1 = joint1 en el traspaso - angulo inicial del tomate (deg); {n} estados")
fila("TODOS", torch.ones(n, dtype=torch.bool))
for lo, hi in ((0, 60), (60, 100), (100, 150), (150, 241)):
    fila(f"paso {lo}-{hi - 1}", (paso >= lo) & (paso < hi))
fila("angulo inicial > +40", ang > 40)
fila("angulo inicial entre -40 y +40", ang.abs() <= 40)
fila("angulo inicial < -40", ang < -40)
fila("BANDA", d["banda"])
fila("MESA", ~d["banda"])
big = (sh.abs() > 20)
if int(big.sum()) > 0:
    print(f"[W] los {int(big.sum())} estados con |giro|>20 deg: paso mediano {float(paso[big].median()):.0f} (todos: {float(paso.median()):.0f}) | angulo inicial mediano {float(ang[big].median()):+.1f} | radio inicial mediano {float(d['r0'][big].median()):.1f} cm")
