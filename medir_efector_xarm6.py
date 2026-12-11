"""Mide donde esta el efector del xArm6 en Isaac Lab (v3.0.0-beta2). Sin entrenar."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Medicion del efector del xArm6")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base en metros")
parser.add_argument("--pasos", type=int, default=120, help="pasos de fisica para asentar cada pose")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

XARM6_USD = f"{ISAAC_NUCLEUS_DIR}/Robots/Ufactory/xarm6/xarm6.usd"

XARM6_CFG = ArticulationCfg(
    prim_path="/World/Robot",
    articulation_root_prim_path="/root_joint",
    spawn=sim_utils.UsdFileCfg(usd_path=XARM6_USD),
    actuators={
        "todas": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None),
    },
)


def fmt(v):
    return "[" + ", ".join(f"{float(x):.4f}" for x in v) + "]"


def rotar(q, v):
    """Rota el vector v con el cuaternion q = (x, y, z, w)."""
    qv = q[:3]
    w = q[3]
    t = 2.0 * torch.linalg.cross(qv, v)
    return v + w * t + torch.linalg.cross(qv, t)


def rotar_inv(q, v):
    return rotar(torch.cat([-q[:3], q[3:]]), v)


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    XARM6_CFG.init_state.pos = (0.0, 0.0, args_cli.altura)
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    robot = Articulation(cfg=XARM6_CFG)
    sim.reset()

    idx = {n: i for i, n in enumerate(robot.data.body_names)}
    drive_ids, _ = robot.find_joints("drive_joint")
    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()
    ex = torch.tensor([1.0, 0.0, 0.0])
    ey = torch.tensor([0.0, 1.0, 0.0])
    ez = torch.tensor([0.0, 0.0, 1.0])

    def asentar(valor):
        tgt = q0.clone()
        tgt[:, drive_ids] = valor
        for _ in range(args_cli.pasos):
            robot.set_joint_position_target_index(target=tgt)
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)

    def medir(etiqueta):
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        quat = robot.data.body_link_quat_w.torch[0].cpu()
        base = robot.data.root_link_pos_w.torch[0].cpu()
        print(f"\n--- {etiqueta} ---")
        print("origen del robot (root_link_pos_w):", fmt(base))
        print("cuerpo | pos mundo | pos relativa al origen del robot")
        for n, i in idx.items():
            print(f"{n} | {fmt(pos[i])} | {fmt(pos[i] - base)}")
        for n in ("link6", "xarm_gripper_base_link"):
            q = quat[idx[n]]
            print(f"ejes de {n} en el mundo: x={fmt(rotar(q, ex))} y={fmt(rotar(q, ey))} z={fmt(rotar(q, ez))}")
        gb = idx["xarm_gripper_base_link"]
        izq, der = idx["left_finger"], idx["right_finger"]
        medio = 0.5 * (pos[izq] + pos[der])
        d_w = medio - pos[gb]
        d_l = rotar_inv(quat[gb], d_w)
        print("punto medio de los dedos menos base de la pinza (mundo):", fmt(d_w))
        print("lo mismo en ejes de la base de la pinza:", fmt(d_l), "distancia:", f"{float(d_w.norm()):.4f}")
        print("separacion entre origenes de los dedos:", f"{float((pos[izq] - pos[der]).norm()):.4f}")

    print("\n=== medicion del efector ===")
    print("cuerpos:", list(idx.keys()))
    asentar(0.0)
    medir("pinza abierta (drive_joint = 0.00)")
    asentar(0.85)
    medir("pinza cerrada (drive_joint = 0.85)")
    print("\n=== fin ===")


if __name__ == "__main__":
    main()
    simulation_app.close()
