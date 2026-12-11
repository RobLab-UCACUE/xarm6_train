"""Inspecciona el xArm6 tal como lo lee Isaac Lab (v3.0.0-beta2). Sin entrenar."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Inspeccion del xArm6")
parser.add_argument("--altura", type=float, default=0.0, help="altura z de la base en metros")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math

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
        # None = Isaac Lab usa los valores que trae el USD (segun su documentacion)
        "todas": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None),
    },
)


def leer(robot, nombre):
    try:
        return getattr(robot.data, nombre).torch[0].cpu()
    except Exception as e:  # noqa: BLE001
        print(f"[AVISO] no pude leer data.{nombre}: {e!r}")
        return None


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    XARM6_CFG.init_state.pos = (0.0, 0.0, args_cli.altura)
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    print("USD:", XARM6_USD)
    robot = Articulation(cfg=XARM6_CFG)
    sim.reset()

    names = robot.data.joint_names
    print("\n=== xArm6 vista por Isaac Lab ===")
    print("n articulaciones:", len(names))
    print("articulaciones:", names)
    print("cuerpos:", robot.data.body_names)

    lim = leer(robot, "joint_pos_limits")
    vel = leer(robot, "joint_vel_limits")
    eff = leer(robot, "joint_effort_limits")
    kp = leer(robot, "joint_stiffness")
    kd = leer(robot, "joint_damping")
    arm = leer(robot, "joint_armature")
    q0 = leer(robot, "default_joint_pos")

    print("\nvalores crudos (sin convertir) y limites tambien en grados si fueran radianes")
    print("nombre | lim_inf | lim_sup | (grados) | vel_max | esfuerzo | rigidez | amort | armadura | pos_ini")
    for i, n in enumerate(names):
        def g(t, j=None):
            if t is None:
                return float("nan")
            return float(t[i]) if j is None else float(t[i][j])
        lo, hi = g(lim, 0), g(lim, 1)
        print(
            f"{n} | {lo:.4f} | {hi:.4f} | ({math.degrees(lo):.1f}, {math.degrees(hi):.1f}) | "
            f"{g(vel):.4f} | {g(eff):.4f} | {g(kp):.5f} | {g(kd):.5f} | {g(arm):.5f} | {g(q0):.4f}"
        )

    # unos pasos de fisica para ver si algo se desborda
    dt = sim.get_physics_dt()
    for _ in range(120):
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)
    qf = robot.data.joint_pos.torch[0].cpu()
    desv = (qf - q0).abs().max().item() if q0 is not None else float("nan")
    print(f"\ndesviacion maxima respecto a la pose inicial tras 120 pasos: {desv:.5f}")
    print("pos tras 120 pasos:", [round(float(x), 4) for x in qf])
    print("=== fin ===")


if __name__ == "__main__":
    main()
    simulation_app.close()
