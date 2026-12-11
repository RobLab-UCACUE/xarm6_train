import ast, os, shutil
p = os.path.expanduser("~/xarm6_lab/diagnostico_q1_por_posicion.py")
s = open(p).read()
cambios = [
 ("        lfin = torch.zeros(n, device=dev)\n        for t in range(T):\n            obs, rew, term, trunc, _ = env.step(pol(o))\n",
  "        lfin = torch.zeros(n, device=dev)\n        snaps = {}\n        for t in range(T):\n            obs, rew, term, trunc, _ = env.step(pol(o))\n            if (t + 1) in (20, 30, 60, 120):\n                snaps[t + 1] = torch.rad2deg(robot.data.joint_pos.torch[:, j1].clone())\n"),
 ('    print("[Q] === fin ===")\n',
  '    print("[Q] q1 medio por bin y tiempo: paso 20 | 30 | 60 | 120 | final (240)")\n'
  '    for lo, hi in [(-4.5, -3.0), (-3.0, -1.5), (-1.5, 0.0), (0.0, 1.5), (1.5, 3.0), (3.0, 4.5), (4.5, 5.5)]:\n'
  '        m = (dy >= lo) & (dy < hi) & v\n'
  '        if int(m.sum()) == 0:\n'
  '            continue\n'
  '        f = " | ".join(f"{float(snaps[k][m].mean()):+.1f}" for k in (20, 30, 60, 120))\n'
  '        print(f"[Q] [{lo:+.1f},{hi:+.1f}) | n={int(m.sum())} | {f} | {float(q1[m].mean()):+.1f}")\n'
  '    print("[Q] === fin ===")\n'),
]
for viejo, nuevo in cambios:
    assert s.count(viejo) == 1, f"{s.count(viejo)} coincidencias en: {viejo[:50]!r}"
    s = s.replace(viejo, nuevo)
ast.parse(s)
shutil.copy(p, p + ".pre_tiempos")
open(p, "w").write(s)
print("parche aplicado; copia:", p + ".pre_tiempos")
