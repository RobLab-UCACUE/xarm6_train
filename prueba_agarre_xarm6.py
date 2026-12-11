"""Prueba de agarre del xArm6 en Isaac Lab (v3.0.0-beta2): cubo en el suelo, movimientos preprogramados."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba de agarre con un cubo")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base en metros")
parser.add_argument("--lado", type=float, default=0.04, help="lado del cubo en metros")
parser.add_argument("--masa", type=float, default=0.05, help="masa del cubo en kg (provisional)")
parser.add_argument("--cubo_x", type=float, default=0.393, help="posicion x del cubo en metros")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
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

J3 = -0.8  # joint3 fijo; joint5 = -(joint2 + joint3) mantiene la pinza hacia abajo


def fmt(v):
    return "[" + ", ".join(f"{float(x):.3f}" for x in v) + "]"


def main():
    L = args_cli.lado
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    XARM6_CFG.init_state.pos = (0.0, 0.0, args_cli.altura)
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    robot = Articulation(cfg=XARM6_CFG)
    cubo = RigidObject(
        cfg=RigidObjectCfg(
            prim_path="/World/Cubo",
            spawn=sim_utils.CuboidCfg(
                size=(L, L, L),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=args_cli.masa),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.2)),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(args_cli.cubo_x, 0.0, L / 2)),
        )
    )
    sim.reset()

    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    idx = {n: i for i, n in enumerate(robot.data.body_names)}
    izq, der = idx["left_finger"], idx["right_finger"]
    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()

    def paso(j2, pinza):
        tgt = q0.clone()
        tgt[:, jx["joint2"]] = j2
        tgt[:, jx["joint3"]] = J3
        tgt[:, jx["joint5"]] = -(j2 + J3)
        tgt[:, jx["drive_joint"]] = pinza
        robot.set_joint_position_target_index(target=tgt)
        robot.write_data_to_sim()
        cubo.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cubo.update(dt)

    def tramo(j2_ini, j2_fin, p_ini, p_fin, n):
        for k in range(n):
            a = (k + 1) / n
            paso(j2_ini + a * (j2_fin - j2_ini), p_ini + a * (p_fin - p_ini))

    def informe(nombre):
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        q = robot.data.joint_pos.torch[0].cpu()
        c = cubo.data.root_pos_w.torch[0].cpu()
        tcp = 0.5 * (pos[izq] + pos[der])
        sep = float((pos[izq] - pos[der]).norm())
        zd = float(min(pos[izq][2], pos[der][2]))
        print(
            f"{nombre:<9} | drive={float(q[jx['drive_joint']]):.3f} | sep_dedos={sep:.4f} | z_dedos={zd:.3f}"
            f" | cubo={fmt(c)} | tcp_mundo={fmt(tcp)} | cubo-tcp={fmt(c - tcp)}"
        )
        return c

    print("\n=== prueba de agarre ===")
    print(f"cubo: lado={L} m, masa={args_cli.masa} kg, x={args_cli.cubo_x}, base del robot a z={args_cli.altura}")
    tramo(0.0, 0.0, 0.0, 0.0, 150)
    informe("espera")
    tramo(0.0, 0.8, 0.0, 0.0, 240)
    tramo(0.8, 0.8, 0.0, 0.0, 60)
    informe("bajado")
    tramo(0.8, 0.8, 0.0, 0.85, 90)
    tramo(0.8, 0.8, 0.85, 0.85, 90)
    informe("cerrada")
    tramo(0.8, 0.4, 0.85, 0.85, 120)
    informe("sube 50%")
    tramo(0.4, 0.0, 0.85, 0.85, 120)
    tramo(0.0, 0.0, 0.85, 0.85, 60)
    c = informe("elevada")
    subio = float(c[2]) > L / 2 + 0.04
    print(f"\ncubo con z del centro = {float(c[2]):.3f} m (en reposo: {L / 2:.3f}); "
          f"criterio de Claude: subio si z > {L / 2 + 0.04:.3f} -> {'SI' if subio else 'NO'}")
    print("=== fin ===")


if __name__ == "__main__":
    main()
    simulation_app.close()
