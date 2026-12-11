"""Cinematica de la punta de la pinza v2: barrido de poses del brazo solo (sin mesa), ajuste lineal y cinematica inversa (planar) de los 7 tomates y la pose de reposo."""
import argparse
import json
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Cinematica de la punta + IK de los tomates")
parser.add_argument("--altura", type=float, default=0.165, help="z de la base del robot sobre la mesa (m)")
parser.add_argument("--pasos", type=int, default=40, help="pasos de fisica por pose del barrido")
parser.add_argument("--j2_min", type=float, default=-0.3)
parser.add_argument("--j2_max", type=float, default=1.5)
parser.add_argument("--j2_paso", type=float, default=0.1)
parser.add_argument("--j3_min", type=float, default=-2.2)
parser.add_argument("--j3_max", type=float, default=0.15)
parser.add_argument("--j3_paso", type=float, default=0.15)
parser.add_argument("--punta_z", type=float, default=0.010, help="altura del tcp sobre la superficie al agarrar (m)")
parser.add_argument("--previo", type=float, default=0.10, help="altura extra de la pose previa al agarre (m)")
parser.add_argument("--home_r", type=float, default=0.30, help="distancia del tcp de reposo al eje del brazo (m)")
parser.add_argument("--home_z", type=float, default=0.25, help="altura del tcp de reposo sobre la mesa (m)")
parser.add_argument("--salida", type=str, default="~/xarm6_lab/herramientas/assets_y_escena/cinematica_pinza3.json")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import SimulationContext

USD = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2.usd")
CFG = ArticulationCfg(
    prim_path="/World/Robot",
    articulation_root_prim_path="/root_joint",
    spawn=sim_utils.UsdFileCfg(usd_path=USD),
    actuators={
        "brazo_placa": ImplicitActuatorCfg(joint_names_expr=["joint.*", "placa_joint"], stiffness=None, damping=None),
        "dedos": ImplicitActuatorCfg(joint_names_expr=["dedo.*_joint"], stiffness=5.0, damping=0.1, effort_limit_sim=0.25),
    },
)
PUNTA_LOCAL = torch.tensor([0.0384, 0.0, 0.214])
G = 22.79
# Del Setup.step / escena: (x, y, superficie donde apoya)
BANDA_Z, BANDEJA_FONDO = 0.087, 0.007
TOMATES = [
    (0.5045, 0.0035, "banda"), (0.6045, 0.1035, "banda"), (0.4795, 0.2035, "banda"), (0.4295, 0.3785, "banda"),
    (-0.3755, 0.0035, "bandeja"), (-0.3855, 0.3035, "bandeja"), (-0.3705, -0.2965, "bandeja"),
]


def rotar(q, v):
    t = 2.0 * torch.linalg.cross(q[:3], v)
    return v + q[3] * t + torch.linalg.cross(q[:3], t)


def filas(q2, q3, q5, s):
    a1, a2, a3 = s * q2, s * (q2 + q3), s * (q2 + q3 + q5)
    fx = [1, 0, math.cos(a1), -math.sin(a1), math.cos(a2), -math.sin(a2), math.cos(a3), -math.sin(a3)]
    fz = [0, 1, math.sin(a1), math.cos(a1), math.sin(a2), math.cos(a2), math.sin(a3), math.cos(a3)]
    return fx, fz


def ajustar(datos, s):
    """datos: lista de (q2, q3, q5, x, z). Minimos cuadrados lineales con rechazo de atipicos. Devuelve (u, rms, n)."""
    A, b = [], []
    for q2, q3, q5, x, z in datos:
        fx, fz = filas(q2, q3, q5, s)
        A += [fx, fz]
        b += [x, z]
    A, b = np.array(A), np.array(b)
    keep = np.ones(len(b), bool)
    for _ in range(4):
        u, *_ = np.linalg.lstsq(A[keep], b[keep], rcond=None)
        res = np.abs(A @ u - b)
        pares = np.maximum(res[0::2], res[1::2])
        lim = max(3 * np.median(pares), 0.003)
        nk = np.repeat(pares < lim, 2)
        if nk.sum() == keep.sum():
            break
        keep = nk
    rms = float(np.sqrt(np.mean((A[keep] @ u - b[keep]) ** 2)))
    return u, rms, int(keep.sum() // 2)


def fk(u, q2, q3, q5, s):
    fx, fz = filas(q2, q3, q5, s)
    return float(np.dot(fx, u)), float(np.dot(fz, u))


def ik(u, s, x, z):
    """q5 = -(q2+q3): el tercer eslabon queda constante y se funde en c. Devuelve [(q2, q3, q5)] con las dos ramas."""
    c = np.array([u[0] + u[6], u[1] + u[7]])
    v1, v2 = np.array(u[2:4]), np.array(u[4:6])
    d = np.array([x, z]) - c
    P = d[0] * v1[0] + d[1] * v1[1]
    Q = -d[0] * v1[1] + d[1] * v1[0]
    K = (d @ d + v1 @ v1 - v2 @ v2) / 2
    R0 = math.hypot(P, Q)
    if abs(K) > R0:
        return []
    dl = math.atan2(Q, P)
    sol = []
    for sg in (1, -1):
        a1 = dl + sg * math.acos(K / R0)
        w = d - np.array([math.cos(a1) * v1[0] - math.sin(a1) * v1[1], math.sin(a1) * v1[0] + math.cos(a1) * v1[1]])
        a2 = math.atan2(w[1], w[0]) - math.atan2(v2[1], v2[0])
        q2 = a1 / s
        q3 = a2 / s - q2
        wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi
        q2, q3 = wrap(q2), wrap(q3)
        sol.append((q2, q3, -(q2 + q3)))
    return sol


def elegir(sols, lims):
    """Entre las ramas de IK, las que cumplen los limites de joint2, joint3 y joint5 (margen 0,02 rad); la de menor |q2|+|q3|."""
    ok = []
    for q2, q3, q5 in sols:
        if all(lo + 0.02 <= q <= hi - 0.02 for q, (lo, hi) in zip((q2, q3, q5), lims)):
            ok.append((abs(q2) + abs(q3), (q2, q3, q5)))
    return min(ok)[1] if ok else None


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    suelo = sim_utils.GroundPlaneCfg()
    suelo.func("/World/defaultGroundPlane", suelo, translation=(0.0, 0.0, -0.9))
    luz = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    luz.func("/World/Light", luz)
    CFG.init_state.pos = (0.0, 0.0, args_cli.altura)
    robot = Articulation(cfg=CFG)
    sim.reset()

    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    bx = {n: i for i, n in enumerate(robot.data.body_names)}
    pid = jx["placa_joint"]
    fid = [jx[f"dedo{i}_joint"] for i in (1, 2, 3)]
    idedo = [bx[f"dedo{i}"] for i in (1, 2, 3)]
    lim = robot.data.joint_pos_limits.torch[0].cpu()
    th_min, th_max = float(lim[fid[0]][0]), float(lim[fid[0]][1])
    lims = [(float(lim[jx[n]][0]), float(lim[jx[n]][1])) for n in ("joint2", "joint3", "joint5")]
    print("[R] limites joint2, joint3, joint5 (rad):", [tuple(round(v, 3) for v in l) for l in lims])
    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()

    def paso(q2, q3, q5):
        tgt = q0.clone()
        tgt[:, jx["joint2"]], tgt[:, jx["joint3"]], tgt[:, jx["joint5"]] = q2, q3, q5
        tgt[:, pid] = -0.025
        d_real = robot.data.joint_pos.torch[:, pid:pid + 1]
        tgt[:, fid] = torch.clamp(-G * d_real, min=th_min, max=th_max).expand(-1, 3)
        robot.set_joint_position_target_index(target=tgt)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)

    def tcp():
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        quat = robot.data.body_link_quat_w.torch[0].cpu()
        return torch.stack([pos[i] + rotar(quat[i], PUNTA_LOCAL) for i in idedo]).mean(0)

    datos = []
    j2s = np.arange(args_cli.j2_min, args_cli.j2_max + 1e-9, args_cli.j2_paso)
    j3s = np.arange(args_cli.j3_min, args_cli.j3_max + 1e-9, args_cli.j3_paso)
    print(f"[R] barrido: {len(j2s)} x {len(j3s)} poses, {args_cli.pasos} pasos cada una (brazo solo, joint1 = joint4 = joint6 = 0, joint5 = -(joint2+joint3))")
    saltadas = 0
    for k2, q2 in enumerate(j2s):
        for q3 in (j3s if k2 % 2 == 0 else j3s[::-1]):
            q5 = -(q2 + q3)
            if not (lims[2][0] <= q5 <= lims[2][1]):
                saltadas += 1
                continue
            for _ in range(args_cli.pasos):
                paso(float(q2), float(q3), float(q5))
            q = robot.data.joint_pos.torch[0].cpu()
            p = tcp()
            datos.append((float(q[jx["joint2"]]), float(q[jx["joint3"]]), float(q[jx["joint5"]]), float(p[0]), float(p[2])))
        print(f"[R] joint2 = {q2:.2f} listo ({len(datos)} poses)")
    print(f"[R] poses medidas: {len(datos)} (saltadas por limite de joint5: {saltadas})")

    res = {s: ajustar(datos, s) for s in (1, -1)}
    s = min(res, key=lambda k: res[k][1])
    u, rms, n = res[s]
    print(f"[R] ajuste: sentido s={s:+d} | rms={rms * 1000:.2f} mm con {n} de {len(datos)} poses (el otro sentido: {res[-s][1] * 1000:.1f} mm)")
    print("[R] parametros u =", [round(float(v), 4) for v in u])

    salida = {"s": s, "u": [float(v) for v in u], "rms_m": rms, "poses_usadas": n, "poses_medidas": len(datos), "altura_base": args_cli.altura, "tomates": [], "reposo": None}
    print("[R] --- IK: tcp objetivo (r = distancia al eje, z sobre la mesa) -> joint1, joint2, joint3, joint5 ---")
    objetivos = []
    for i, (x, y, donde) in enumerate(TOMATES):
        sup = BANDA_Z if donde == "banda" else BANDEJA_FONDO
        objetivos.append((f"tomate{i} ({donde})", math.hypot(x, y), sup + args_cli.punta_z, math.atan2(y, x), i))
    for nombre, r, z, q1, i in objetivos:
        ag = elegir(ik(u, s, r, z), lims)
        pr = elegir(ik(u, s, r, z + args_cli.previo), lims)
        txt_ag = "SIN SOLUCION dentro de limites" if ag is None else "q2=%.3f q3=%.3f q5=%.3f" % ag
        txt_pr = "SIN SOLUCION" if pr is None else "q2=%.3f q3=%.3f q5=%.3f" % pr
        print(f"[R] {nombre:<20} r={r:.3f} z={z:.3f} q1={q1:+.3f} ({math.degrees(q1):+.0f} deg) | agarre: {txt_ag} | previo (+{args_cli.previo:.2f} m): {txt_pr}")
        salida["tomates"].append({"id": i, "nombre": nombre, "r": r, "z": z, "q1": q1, "agarre": ag, "previo": pr})
    rep = elegir(ik(u, s, args_cli.home_r, args_cli.home_z), lims)
    print(f"[R] reposo: tcp r={args_cli.home_r:.2f} z={args_cli.home_z:.2f} -> " + ("SIN SOLUCION" if rep is None else "q2=%.3f q3=%.3f q5=%.3f" % rep))
    salida["reposo"] = {"r": args_cli.home_r, "z": args_cli.home_z, "q": rep}
    ruta = os.path.expanduser(args_cli.salida)
    json.dump(salida, open(ruta, "w"), indent=1)
    print("[R] guardado:", ruta)
    print("[R] === fin ===")


if __name__ == "__main__":
    main()
    simulation_app.close()
