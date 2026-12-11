"""Anade al JSON de cinematica la pose de SOLTAR en una bandeja (IK planar, mismo modelo ajustado)."""
import argparse, json, math, os
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--json", default="~/xarm6_lab/herramientas/assets_y_escena/cinematica_pinza3.json")
p.add_argument("--x", type=float, default=-0.375)
p.add_argument("--y", type=float, default=-0.080)
p.add_argument("--z", type=float, default=0.120, help="altura del tcp al soltar (m sobre la mesa)")
a = p.parse_args()
ruta = os.path.expanduser(a.json)
d = json.load(open(ruta))
u, s = d["u"], d["s"]
LIMS = [(-2.059, 2.094), (-3.927, 0.192), (-1.693, 3.142)]


def ik(u, s, x, z):
    c = np.array([u[0] + u[6], u[1] + u[7]])
    v1, v2 = np.array(u[2:4]), np.array(u[4:6])
    dd = np.array([x, z]) - c
    P = dd[0] * v1[0] + dd[1] * v1[1]
    Q = -dd[0] * v1[1] + dd[1] * v1[0]
    K = (dd @ dd + v1 @ v1 - v2 @ v2) / 2
    R0 = math.hypot(P, Q)
    if abs(K) > R0:
        return []
    dl = math.atan2(Q, P)
    sol = []
    wrap = lambda t: (t + math.pi) % (2 * math.pi) - math.pi
    for sg in (1, -1):
        a1 = dl + sg * math.acos(K / R0)
        w = dd - np.array([math.cos(a1) * v1[0] - math.sin(a1) * v1[1], math.sin(a1) * v1[0] + math.cos(a1) * v1[1]])
        a2 = math.atan2(w[1], w[0]) - math.atan2(v2[1], v2[0])
        q2 = a1 / s
        q3 = a2 / s - q2
        q2, q3 = wrap(q2), wrap(q3)
        sol.append((q2, q3, -(q2 + q3)))
    return sol


def elegir(sols):
    ok = [(abs(q2) + abs(q3), (q2, q3, q5)) for q2, q3, q5 in sols
          if all(lo + 0.02 <= q <= hi - 0.02 for q, (lo, hi) in zip((q2, q3, q5), LIMS))]
    return min(ok)[1] if ok else None


r = math.hypot(a.x, a.y)
q1 = math.atan2(a.y, a.x)
sol = elegir(ik(u, s, r, a.z))
print(f"destino x={a.x} y={a.y} z_tcp={a.z} | r={r:.3f} q1={q1:+.3f} ({math.degrees(q1):+.0f} deg) | " + ("SIN SOLUCION" if sol is None else "q2=%.3f q3=%.3f q5=%.3f" % sol))
d["destino"] = {"x": a.x, "y": a.y, "z": a.z, "r": r, "q1": q1, "suelta": sol}
json.dump(d, open(ruta, "w"), indent=1)
print("guardado en", ruta)
