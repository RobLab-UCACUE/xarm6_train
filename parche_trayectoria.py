"""25-nov: agrega la trayectoria (altura tomate, inclinacion, joint2/3/5) a diagnostico_articulaciones.py."""
import shutil, os
ruta = os.path.expanduser("~/xarm6_lab/diagnostico_articulaciones.py")
shutil.copy(ruta, ruta + ".pre_trayectoria")
s = open(ruta).read()
a1 = "        lfin = torch.zeros(n, device=dev)\n"
a2 = "            lfin = tomate.data.root_pos_w.torch[:, 2] - z0\n"
a3 = '    print("[J] === fin ===")\n'
for a in (a1, a2, a3):
    assert s.count(a) == 1, f"ancla no unica o ausente: {a!r}"
s = s.replace(a1, a1 + "        zs = torch.zeros(T, n, device=dev)\n")
s = s.replace(a2, a2 + "            zs[t] = lfin\n")
bloque = '''    m = v & ok
    if int(m.sum()) > 0:
        print("[J] TRAYECTORIA (solo levantados, media): paso | altura tomate (cm) | inclinacion (deg) | joint2 | joint3 | joint5")
        for t in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 150, 180, 210, 240]:
            if t > T:
                continue
            print(f"[J] t={t} | {float(zs[t - 1][m].mean()) * 100:.1f} | {float(tilt[t - 1][m].mean()):.1f} | {float(qs[t - 1, m, 1].mean()):+.1f} | {float(qs[t - 1, m, 2].mean()):+.1f} | {float(qs[t - 1, m, 4].mean()):+.1f}")
'''
s = s.replace(a3, bloque + a3)
open(ruta, "w").write(s)
print("parche aplicado")
