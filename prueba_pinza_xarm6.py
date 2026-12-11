"""Prueba de la pinza del xArm6 en Isaac Lab v3.0.0-beta2: abre y cierra drive_joint."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba de la pinza del xArm6")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base en metros")
parser.add_argument("--pasos", type=int, default=240, help="pasos de fisica por fase")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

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


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    XARM6_CFG.init_state.pos = (0.0, 0.0, args_cli.altura)
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    robot = Articulation(cfg=XARM6_CFG)
    sim.reset()

    names = robot.data.joint_names
    drive_ids, _ = robot.find_joints("drive_joint")
    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()
    print("\n=== prueba de la pinza ===")
    print("paso de fisica (s):", dt)
    print("articulaciones de la pinza:", names[6:])

    def mostrar(etiqueta):
        q = robot.data.joint_pos.torch[0].cpu()
        pinza = [round(float(x), 3) for x in q[6:]]
        desv_brazo = (q[:6] - q0[0, :6].cpu()).abs().max().item()
        print(f"{etiqueta:<28} pinza={pinza}  desv_brazo={desv_brazo:.5f}")

    def fase(titulo, valor):
        tgt = q0.clone()
        tgt[:, drive_ids] = valor
        n = args_cli.pasos
        for k in range(n):
            robot.set_joint_position_target_index(target=tgt)
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
            if k == n // 4:
                mostrar(f"{titulo} (25 %)")
            if k == n // 2:
                mostrar(f"{titulo} (50 %)")
        mostrar(f"{titulo} (final)")

    mostrar("inicio")
    fase("abierta (0.00)", 0.0)
    fase("cerrada (0.85)", 0.85)
    fase("abierta otra vez (0.00)", 0.0)
    print("=== fin ===")


if __name__ == "__main__":
    main()
    simulation_app.close()
