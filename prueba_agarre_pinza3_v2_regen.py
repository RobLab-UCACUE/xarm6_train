"""Prueba de agarre con la pinza v2 (placa movil + 3 dedos acoplados por codigo) y un cubo."""
import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Agarre con pinza 3 dedos v2")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base del brazo (m)")
parser.add_argument("--forma", choices=["cubo", "esfera"], default="cubo", help="forma del objeto")
parser.add_argument("--lado", type=float, default=0.04, help="lado del cubo (m)")
parser.add_argument("--masa", type=float, default=0.05, help="masa del cubo (kg, provisional)")
parser.add_argument("--cubo_x", type=float, default=2.0, help="x del cubo (m); en --calibrar queda lejos")
parser.add_argument("--cubo_y", type=float, default=0.0, help="y del cubo (m)")
parser.add_argument("--j2", type=float, default=0.9, help="joint2 al bajar (rad), sale de --calibrar")
parser.add_argument("--calibrar", action="store_true", help="solo busca el joint2 con el que la punta llega al suelo")
parser.add_argument("--punta_z", type=float, default=0.010, help="altura objetivo de la punta al bajar (m)")
parser.add_argument("--esf_dedo", type=float, default=1.0, help="esfuerzo maximo de cada dedo (N*m)")
parser.add_argument("--ganancia", type=float, default=22.79, help="rad de dedo por m de placa")
parser.add_argument("--abre", type=float, default=-0.025, help="placa abierta (m)")
parser.add_argument("--cierra", type=float, default=0.020, help="placa cerrada (m)")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso (ver mas lento)")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta al final (Ctrl+C para salir)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import SimulationContext

USD = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2_regen.usd")
CFG = ArticulationCfg(
    prim_path="/World/Robot",
    articulation_root_prim_path="/root_joint",
    spawn=sim_utils.UsdFileCfg(usd_path=USD),
    actuators={
        "brazo_placa": ImplicitActuatorCfg(joint_names_expr=["joint.*", "placa_joint"], stiffness=None, damping=None),
        "dedos": ImplicitActuatorCfg(joint_names_expr=["dedo.*_joint"], stiffness=5.0, damping=0.1, effort_limit_sim=args_cli.esf_dedo),
    },
)
PUNTA_LOCAL = torch.tensor([0.0384, 0.0, 0.214])
J3 = -0.8  # joint3 fijo; joint5 = -(joint2 + joint3) mantiene la pinza hacia abajo
K_PLACA = 700.0  # N/m, rigidez de la placa en el USD (para estimar la fuerza)
UMBRAL_DESFASE = 0.015  # m (elegido por Claude)
UMBRAL_Y = 0.02  # m (elegido por Claude)


def rotar(q, v):
    """q = (x, y, z, w)."""
    t = 2.0 * torch.linalg.cross(q[:3], v)
    return v + q[3] * t + torch.linalg.cross(q[:3], t)


def fmt(v):
    return "[" + ", ".join(f"{float(x):.3f}" for x in v) + "]"


def main():
    L = args_cli.lado
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    CFG.init_state.pos = (0.0, 0.0, args_cli.altura)
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    robot = Articulation(cfg=CFG)
    cubo = RigidObject(
        cfg=RigidObjectCfg(
            prim_path="/World/Cubo",
            spawn=(sim_utils.SphereCfg if args_cli.forma == "esfera" else sim_utils.CuboidCfg)(
                **({"radius": L / 2} if args_cli.forma == "esfera" else {"size": (L, L, L)}),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=args_cli.masa),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.2)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(args_cli.cubo_x, args_cli.cubo_y, L / 2)),
        )
    )
    sim.reset()

    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    bx = {n: i for i, n in enumerate(robot.data.body_names)}
    pid = jx["placa_joint"]
    fid = [jx[f"dedo{i}_joint"] for i in (1, 2, 3)]
    idedo = [bx[f"dedo{i}"] for i in (1, 2, 3)]
    lim = robot.data.joint_pos_limits.torch[0].cpu()
    th_min, th_max = float(lim[fid[0]][0]), float(lim[fid[0]][1])
    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()
    G = args_cli.ganancia

    def puntas():
        """Posicion mundo de la punta de cada dedo (3 x 3)."""
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        quat = robot.data.body_link_quat_w.torch[0].cpu()
        return torch.stack([pos[i] + rotar(quat[i], PUNTA_LOCAL) for i in idedo])

    def paso(j2, placa):
        tgt = q0.clone()
        tgt[:, jx["joint2"]] = j2
        tgt[:, jx["joint3"]] = J3
        tgt[:, jx["joint5"]] = -(j2 + J3)
        tgt[:, pid] = placa
        d_real = robot.data.joint_pos.torch[:, pid:pid + 1]
        tgt[:, fid] = torch.clamp(-G * d_real, min=th_min, max=th_max).expand(-1, 3)
        robot.set_joint_position_target_index(target=tgt)
        robot.write_data_to_sim()
        cubo.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cubo.update(dt)
        if args_cli.pausa > 0:
            time.sleep(args_cli.pausa)

    def tramo(j2_i, j2_f, p_i, p_f, n):
        for k in range(n):
            a = (k + 1) / n
            paso(j2_i + a * (j2_f - j2_i), p_i + a * (p_f - p_i))

    if args_cli.calibrar:
        print("\n=== calibracion: bajar con la pinza abierta hasta que la punta llegue a z =", args_cli.punta_z, "===")
        n = 900
        for k in range(n):
            j2 = 0.0 + 1.5 * (k + 1) / n
            paso(j2, args_cli.abre)
            pt = puntas()
            zmin = float(pt[:, 2].min())
            if k % 100 == 0:
                print(f"[C] j2_obj={j2:.3f} j2_real={float(robot.data.joint_pos.torch[0, jx['joint2']]):.3f} "
                      f"punta_z_min={zmin:.3f} tcp={fmt(pt.mean(0))}")
            if zmin <= args_cli.punta_z:
                tramo(j2, j2, args_cli.abre, args_cli.abre, 60)
                pt = puntas()
                q2 = float(robot.data.joint_pos.torch[0, jx["joint2"]])
                print(f"CAL j2={j2:.3f} x={float(pt.mean(0)[0]):.4f} y={float(pt.mean(0)[1]):.4f} "
                      f"punta_z_min={float(pt[:, 2].min()):.4f} (j2_real={q2:.3f})")
                return
        print("CAL_FALLO: la punta no llego a la altura pedida con j2 <= 1.5 (probar otra --altura)")
        return

    def informe(nombre):
        q = robot.data.joint_pos.torch[0].cpu()
        c = cubo.data.root_pos_w.torch[0].cpu()
        pt = puntas()
        tcp = pt.mean(0)
        d = float(q[pid])
        radios = [float(torch.hypot(p[0] - tcp[0], p[1] - tcp[1])) * 1000 for p in pt]
        f_placa = K_PLACA * (args_cli.cierra - d) if nombre.startswith(("cerrada", "elevada")) else float("nan")
        print(
            f"[G] {nombre:<9} | placa={d * 1000:.2f} mm | theta={[round(float(q[j]), 3) for j in fid]}"
            f" | radio_puntas_mm={[round(r, 1) for r in radios]} | F_placa_aprox={f_placa:.1f} N"
            f" | cubo={fmt(c)} | tcp={fmt(tcp)} | cubo-tcp={fmt(c - tcp)}"
        )
        return c, tcp

    print("\n=== agarre con pinza v2 ===")
    print(f"[G] cubo lado={L} m masa={args_cli.masa} kg en x={args_cli.cubo_x} y={args_cli.cubo_y}; j2={args_cli.j2}; base a z={args_cli.altura}")
    tramo(0.0, 0.0, 0.0, args_cli.abre, 150)
    c_ini, _ = informe("espera")
    tramo(0.0, args_cli.j2, args_cli.abre, args_cli.abre, 300)
    tramo(args_cli.j2, args_cli.j2, args_cli.abre, args_cli.abre, 90)
    c_baj, _ = informe("bajado")
    print(f"[G] desplaz_bajada = {float((c_baj - c_ini).norm()):.4f} m (cubo movido por los dedos abiertos al bajar)")
    tramo(args_cli.j2, args_cli.j2, args_cli.abre, args_cli.cierra, 150)
    tramo(args_cli.j2, args_cli.j2, args_cli.cierra, args_cli.cierra, 150)
    c_cer, tcp_cer = informe("cerrada")
    off0 = c_cer - tcp_cer
    tramo(args_cli.j2, 0.0, args_cli.cierra, args_cli.cierra, 300)
    tramo(0.0, 0.0, args_cli.cierra, args_cli.cierra, 90)
    c_fin, tcp_fin = informe("elevada")
    off1 = c_fin - tcp_fin
    cambio = float((off1 - off0).abs().max())
    y_tcp = abs(float(tcp_fin[1]))
    alto = float(c_fin[2]) > L / 2 + 0.04
    ok = alto and cambio < UMBRAL_DESFASE and y_tcp < UMBRAL_Y
    print(
        f"[G] veredicto = {'AGARRE NORMAL' if ok else 'NO NORMAL'} | cubo_alto={alto} | cambio_desfase={cambio:.4f} m "
        f"(umbral {UMBRAL_DESFASE}) | |y_tcp|={y_tcp:.4f} m (umbral {UMBRAL_Y})"
    )
    print("=== fin ===")
    if args_cli.esperar:
        print("ventana abierta. Ctrl+C en la terminal para salir.")
        while simulation_app.is_running():
            paso(0.0, args_cli.cierra)


if __name__ == "__main__":
    main()
    simulation_app.close()
