"""Escena propia: xArm6 sobre bloque, mesa con medidas reales y cubo (sin entorno, sin entrenar)."""
import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Escena xArm6 + mesa + cubo")
parser.add_argument("--altura", type=float, default=0.165, help="z de la base del robot sobre la mesa (m)")
parser.add_argument("--lado", type=float, default=0.04, help="lado del cubo (m)")
parser.add_argument("--masa", type=float, default=0.05, help="masa del cubo (kg), provisional")
parser.add_argument("--cubo_x", type=float, default=0.35, help="x del cubo (m)")
parser.add_argument("--pasos", type=int, default=240, help="pasos de fisica")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso (para ver mas lento)")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta al terminar (Ctrl+C para salir)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.usd
from pxr import Usd, UsdPhysics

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

MESA_TAM = (1.4, 1.4, 0.05)  # superficie en z = 0 (centro en z = -0.025)
BLOQUE_TAM_XY = (0.198, 0.141)  # medidas del usuario; orientacion supuesta
ALTO_DEDO = 0.0596  # borde inferior del dedo bajo su marco (medido el 10-nov)


def caja_fija(ruta, tam, pos, color):
    """Colisionador fijo (sin cuerpo rigido): losa o bloque."""
    cfg = sim_utils.CuboidCfg(
        size=tam,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
    )
    cfg.func(ruta, cfg, translation=pos)


def main():
    L = args_cli.lado
    H = args_cli.altura
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    suelo = sim_utils.GroundPlaneCfg()
    suelo.func("/World/defaultGroundPlane", suelo, translation=(0.0, 0.0, -0.9))
    luz = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    luz.func("/World/Light", luz)
    caja_fija("/World/Mesa", MESA_TAM, (0.0, 0.0, -MESA_TAM[2] / 2), (0.85, 0.78, 0.65))
    caja_fija("/World/Bloque", (*BLOQUE_TAM_XY, H), (0.0, 0.0, H / 2), (0.1, 0.1, 0.1))
    XARM6_CFG.init_state.pos = (0.0, 0.0, H)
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
            init_state=RigidObjectCfg.InitialStateCfg(pos=(args_cli.cubo_x, 0.0, L / 2 + 0.002)),
        )
    )
    sim.reset()

    idx = {n: i for i, n in enumerate(robot.data.body_names)}
    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    izq, der = idx["left_finger"], idx["right_finger"]
    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()

    def paso():
        robot.set_joint_position_target_index(target=q0)
        robot.write_data_to_sim()
        cubo.write_data_to_sim()
        sim.step()
        robot.update(dt)
        cubo.update(dt)
        if args_cli.pausa > 0:
            time.sleep(args_cli.pausa)

    def informe(etiqueta):
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        q = robot.data.joint_pos.torch[0].cpu()
        c = cubo.data.root_pos_w.torch[0].cpu()
        desv = float((q - q0[0].cpu()).abs().max())
        tcp = 0.5 * (pos[izq] + pos[der])
        borde = float(min(pos[izq][2], pos[der][2])) - ALTO_DEDO
        print(
            f"[E] {etiqueta:<10} | cubo=({float(c[0]):.4f}, {float(c[1]):.4f}, {float(c[2]):.4f}) "
            f"(z esperado {L/2:.4f}) | desv_robot={desv:.5f} | drive={float(q[jx['drive_joint']]):.3f} "
            f"| tcp=({float(tcp[0]):.3f}, {float(tcp[1]):.3f}, {float(tcp[2]):.3f}) "
            f"| borde_dedos_sobre_mesa={borde:.3f} | z_min_cuerpos={float(pos[:, 2].min()):.3f}"
        )

    print("\n[E] === escena xArm6 + mesa + cubo ===")
    print(f"[E] base a z={H}, cubo lado={L} masa={args_cli.masa} x={args_cli.cubo_x}, mesa={MESA_TAM}, bloque={(*BLOQUE_TAM_XY, H)}")
    informe("inicio")
    for k in range(args_cli.pasos):
        paso()
        if k + 1 in (30, 120):
            informe(f"paso {k + 1}")
    informe("final")

    stage = omni.usd.get_context().get_stage()
    raiz = stage.GetPrimAtPath("/World/Robot")
    n = 0
    for p in Usd.PrimRange(raiz, Usd.TraverseInstanceProxies()):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            print(f"[E] cuerpo rigido: {p.GetPath()}")
            n += 1
    print(f"[E] cuerpos rigidos bajo /World/Robot: {n}")
    print("[E] === fin ===")
    if args_cli.esperar:
        print("[E] ventana abierta. Ctrl+C en la terminal para salir.")
        while simulation_app.is_running():
            paso()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
    simulation_app.close()
