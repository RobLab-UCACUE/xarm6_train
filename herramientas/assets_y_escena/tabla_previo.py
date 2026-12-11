"""Tabla de pose previa (q2,q3,q5) vs radio r a z_tcp=0.217 (10 cm sobre el agarre). Usa la IK de ik_destino.py. No modifica el JSON de cinematica."""
import json, math, os
import numpy as np

RUTA = os.path.expanduser("~/xarm6_lab/herramientas/assets_y_escena/cinematica_pinza3.json")
SALIDA = os.path.expanduser("~/xarm6_lab/xarm6_tasks/tabla_previo_pinza3.json")
d = json.load(open(RUTA))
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


Z_PREVIO = 0.217
rs = [round(0.30 + 0.01 * i, 2) for i in range(0, 41)]  # 0.30 .. 0.70
filas = []
for r in rs:
    q = elegir(ik(u, s, r, Z_PREVIO))
    filas.append((r, q))
    print(f"r={r:.2f}  " + ("SIN SOLUCION" if q is None else "q2=%+.4f q3=%+.4f q5=%+.4f" % q))

validas = [(r, q) for r, q in filas if q is not None]
saltos = [max(abs(a - b) for a, b in zip(q1, q0)) for (_, q0), (_, q1) in zip(validas, validas[1:])]
print("\nrango valido: r %.2f .. %.2f (%d puntos)" % (validas[0][0], validas[-1][0], len(validas)))
print("salto maximo entre filas vecinas: %.4f rad (si es > 0.2 hay cambio de rama)" % max(saltos))
q = elegir(ik(u, s, 0.5045, Z_PREVIO))
print("r=0.5045:", None if q is None else "q2=%.6f q3=%.6f q5=%.6f" % q, "| JSON previo: 0.256482 -1.083933 0.827451")
json.dump({"z_tcp": Z_PREVIO, "r": [r for r, _ in validas], "q2": [q[0] for _, q in validas], "q3": [q[1] for _, q in validas], "q5": [q[2] for _, q in validas]}, open(SALIDA, "w"), indent=1)
print("guardado en", SALIDA)
