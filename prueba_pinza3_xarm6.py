"""Prueba de la pinza de 3 dedos (xarm6_pinza3.usd): abre, cierra y mide el radio de las puntas."""
import argparse
import time
import math
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba pinza 3 dedos")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base del brazo (m)")
parser.add_argument("--pasos", type=int, default=240, help="pasos de fisica por fase")
parser.add_argument("--pivote_z", type=float, default=0.13, help="el mismo del generador (solo para el valor esperado)")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso (para ver mas lento)")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta abriendo y cerrando en bucle (Ctrl+C para salir)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch
import omni.usd
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import SimulationContext

USD = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3.usd")
CFG = ArticulationCfg(
    prim_path="/World/Robot",
    articulation_root_prim_path="/root_joint",
    spawn=sim_utils.UsdFileCfg(usd_path=USD),
    actuators={"todas": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)},
)
PUNTA_LOCAL = torch.tensor([0.0384, 0.0, 0.214])  # cara interior de la punta, marco local del dedo
PIVOTE_X = 0.0392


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

    stage = omni.usd.get_context().get_stage()
    g = stage.GetPrimAtPath("/World/Robot/gripper")
    print("\n=== prueba pinza 3 dedos ===")
    print("[P] /World/Robot/gripper valido:", g.IsValid(), "| definido:", g.IsDefined() if g.IsValid() else None)
    names = list(robot.data.joint_names)
    bnames = list(robot.data.body_names)
    print("[P] articulaciones:", names)
    print("[P] cuerpos:", bnames)

    fid = [names.index(f"dedo{i}_joint") for i in (1, 2, 3)]
    ib = bnames.index("base_link")
    il6 = bnames.index("link6")
    idedo = [bnames.index(f"dedo{i}") for i in (1, 2, 3)]
    lim = robot.data.joint_pos_limits.torch[0].cpu()
    kp = robot.data.joint_stiffness.torch[0].cpu()
    kd = robot.data.joint_damping.torch[0].cpu()
    ef = robot.data.joint_effort_limits.torch[0].cpu()
    for i, j in enumerate(fid, start=1):
        print(f"[P] dedo{i}_joint limites(rad)=({float(lim[j][0]):.4f}, {float(lim[j][1]):.4f}) "
              f"rigidez={float(kp[j]):.4f} amort={float(kd[j]):.5f} esfuerzo_max={float(ef[j]):.3f}")
    cierra, abre = float(lim[fid[0]][0]), float(lim[fid[0]][1])

    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()
    pz = args_cli.pivote_z

    def esperado(th):
        dx, dz = 0.0384 - PIVOTE_X, 0.214 - pz
        rad = PIVOTE_X + dx * math.cos(th) + dz * math.sin(th)
        zz = pz - dx * math.sin(th) + dz * math.cos(th)
        return rad, zz

    def informe(etiqueta, objetivo):
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        quat = robot.data.body_link_quat_w.torch[0].cpu()
        q = robot.data.joint_pos.torch[0].cpu()
        bq = quat[ib]
        conj = torch.cat([-bq[:3], bq[3:]])
        radios, zs = [], []
        for idx in idedo:
            pw = pos[idx] + rotar(quat[idx], PUNTA_LOCAL)
            rel = rotar(conj, pw - pos[ib])
            radios.append(float(torch.hypot(rel[0], rel[1])) * 1000.0)
            zs.append(float(rel[2]) * 1000.0)
        er, ez = esperado(objetivo)
        desv_brazo = (q[:6] - q0[0, :6].cpu()).abs().max().item()
        dist_l6 = float((pos[ib] - pos[il6]).norm()) * 1000.0
        print(f"[P] {etiqueta:<22} theta={[round(float(q[j]), 3) for j in fid]} "
              f"radio_punta_mm={[round(r, 1) for r in radios]} (esperado {er * 1000:.1f}) "
              f"z_punta_mm={[round(z, 1) for z in zs]} (esperado {ez * 1000:.1f}) "
              f"desv_brazo={desv_brazo:.5f} base-link6_mm={dist_l6:.2f}")

    def fase(titulo, valor):
        tgt = q0.clone()
        tgt[:, fid] = valor
        n = args_cli.pasos
        for k in range(n):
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
    fase("abierta", abre)
    fase("cerrada", cierra)
    fase("pose CAD otra vez", 0.0)
    print("=== fin ===")
    if args_cli.esperar:
        print("ventana abierta: la pinza abre y cierra en bucle. Ctrl+C en la terminal para salir.")
        while simulation_app.is_running():
            fase("abierta", abre)
            fase("cerrada", cierra)


if __name__ == "__main__":
    main()
    simulation_app.close()
