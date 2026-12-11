"""Prueba de la pinza v2 (placa movil + dedos seguidores por mimic): mueve la placa y mide los dedos."""
import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba pinza 3 dedos v2")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base del brazo (m)")
parser.add_argument("--pasos", type=int, default=240, help="pasos de fisica por fase")
parser.add_argument("--ganancia", type=float, default=22.79, help="rad de dedo por m de placa (la del generador)")
parser.add_argument("--abre", type=float, default=-0.025, help="posicion de la placa abierta (m)")
parser.add_argument("--cierra", type=float, default=0.020, help="posicion de la placa cerrada (m)")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso (para ver mas lento)")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta en bucle (Ctrl+C para salir)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import SimulationContext

USD = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2_dbg.usd")
CFG = ArticulationCfg(
    prim_path="/World/Robot",
    articulation_root_prim_path="/root_joint",
    spawn=sim_utils.UsdFileCfg(usd_path=USD),
    actuators={
        "brazo_placa": ImplicitActuatorCfg(joint_names_expr=["joint.*", "placa_joint"], stiffness=None, damping=None),
        "dedos": ImplicitActuatorCfg(joint_names_expr=["dedo.*_joint"], stiffness=5.0, damping=0.1, effort_limit_sim=1.0),
    },
)
PUNTA_LOCAL = torch.tensor([0.0384, 0.0, 0.214])
PIVOTE_X, PIVOTE_Z = 0.0392, 0.141


def rotar(q, v):
    """q = (x, y, z, w)."""
    t = 2.0 * torch.linalg.cross(q[:3], v)
    return v + q[3] * t + torch.linalg.cross(q[:3], t)


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    CFG.init_state.pos = (0.0, 0.0, args_cli.altura)
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    robot = Articulation(cfg=CFG)
    sim.reset()

    names = list(robot.data.joint_names)
    bnames = list(robot.data.body_names)
    print("\n=== prueba pinza v2 ===")
    print("[P] articulaciones:", names)
    print("[P] cuerpos:", bnames)
    pid = names.index("placa_joint")
    fid = [names.index(f"dedo{i}_joint") for i in (1, 2, 3)]
    ib, ipl = bnames.index("base_link"), bnames.index("placa")
    idedo = [bnames.index(f"dedo{i}") for i in (1, 2, 3)]
    lim = robot.data.joint_pos_limits.torch[0].cpu()
    kp = robot.data.joint_stiffness.torch[0].cpu()
    kd = robot.data.joint_damping.torch[0].cpu()
    ef = robot.data.joint_effort_limits.torch[0].cpu()
    for nombre, j in [("placa_joint", pid)] + [(f"dedo{i}_joint", fid[i - 1]) for i in (1, 2, 3)]:
        print(f"[P] {nombre} limites=({float(lim[j][0]):.4f}, {float(lim[j][1]):.4f}) "
              f"rigidez={float(kp[j]):.4f} amort={float(kd[j]):.5f} esfuerzo_max={float(ef[j]):.3f}")

    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()
    G = args_cli.ganancia

    def radio_esperado(th):
        dx, dz = 0.0384 - PIVOTE_X, 0.214 - PIVOTE_Z
        return PIVOTE_X + dx * math.cos(th) + dz * math.sin(th)

    def informe(etiqueta, objetivo):
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        quat = robot.data.body_link_quat_w.torch[0].cpu()
        q = robot.data.joint_pos.torch[0].cpu()
        bq = quat[ib]
        conj = torch.cat([-bq[:3], bq[3:]])
        radios = []
        for idx in idedo:
            pw = pos[idx] + rotar(quat[idx], PUNTA_LOCAL)
            rel = rotar(conj, pw - pos[ib])
            radios.append(float(torch.hypot(rel[0], rel[1])) * 1000.0)
        z_placa = float(rotar(conj, pos[ipl] - pos[ib])[2]) * 1000.0
        th_esp = -G * objetivo
        desv_brazo = (q[:6] - q0[0, :6].cpu()).abs().max().item()
        print(f"[P] {etiqueta:<20} placa={float(q[pid]) * 1000:.2f} mm (objetivo {objetivo * 1000:.1f}; z rel. base {z_placa:.2f} mm) "
              f"theta={[round(float(q[j]), 3) for j in fid]} (esperado {th_esp:.3f}) "
              f"radio_punta_mm={[round(r, 1) for r in radios]} (esperado {radio_esperado(th_esp) * 1000:.1f}) "
              f"desv_brazo={desv_brazo:.5f}")

    def fase(titulo, valor):
        tgt = q0.clone()
        tgt[:, pid] = valor
        n = args_cli.pasos
        for k in range(n):
            tgt[:, fid] = torch.clamp(-G * robot.data.joint_pos.torch[:, pid:pid + 1],
                                      min=float(lim[fid[0]][0]), max=float(lim[fid[0]][1])).expand(-1, 3)
            robot.set_joint_position_target_index(target=tgt)
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
            if args_cli.pausa > 0:
                time.sleep(args_cli.pausa)
            if k == n // 4:
                informe(titulo + " (25 %)", valor)
        informe(titulo + " (final)", valor)

    informe("inicio", 0.0)
    fase("pose CAD (0)", 0.0)
    fase("abierta", args_cli.abre)
    fase("cerrada", args_cli.cierra)
    fase("pose CAD otra vez", 0.0)
    print("=== fin ===")
    if args_cli.esperar:
        print("ventana abierta: la placa sube y baja en bucle. Ctrl+C en la terminal para salir.")
        while simulation_app.is_running():
            fase("abierta", args_cli.abre)
            fase("cerrada", args_cli.cierra)


if __name__ == "__main__":
    main()
    simulation_app.close()
