"""Geometria de los dedos del xArm6: (A) descenso sobre suelo vacio hasta frenar, (B) cajas USD de los dedos."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Geometria de los dedos")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base en metros")
parser.add_argument("--pinza", type=float, default=0.0, help="objetivo de drive_joint durante el descenso (0 abierta, 0.85 cerrada)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.usd
from pxr import Usd, UsdGeom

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

J3 = -0.8  # joint3 fijo; joint5 = -(joint2 + joint3) mantiene la pinza hacia abajo


def cajas_usd(robot, izq, der):
    """Parte B: cajas envolventes de left_finger y right_finger en el USD (pose inicial)."""
    try:
        stage = omni.usd.get_context().get_stage()
        visual = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        todo = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide],
        )
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        marco = {"left_finger": pos[izq], "right_finger": pos[der]}
        raiz = stage.GetPrimAtPath("/World/Robot")
        encontrados = 0
        for prim in Usd.PrimRange(raiz, Usd.TraverseInstanceProxies()):
            nombre = prim.GetName()
            if nombre not in marco:
                continue
            encontrados += 1
            m = marco[nombre]
            print(f"[B] {nombre} ruta={prim.GetPath()} marco_mundo=({float(m[0]):.4f}, {float(m[1]):.4f}, {float(m[2]):.4f})")
            for etiqueta, cache in (("visual", visual), ("todo", todo)):
                r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                mn, mx = r.GetMin(), r.GetMax()
                print(
                    f"[B]   caja_{etiqueta}: min=({mn[0]:.4f}, {mn[1]:.4f}, {mn[2]:.4f}) "
                    f"max=({mx[0]:.4f}, {mx[1]:.4f}, {mx[2]:.4f}) | marco_z - min_z = {float(m[2]) - mn[2]:.4f}"
                )
        if encontrados == 0:
            print("[B] no se encontraron prims left_finger / right_finger bajo /World/Robot")
    except Exception as e:  # la parte B no debe romper la A
        print(f"[B] fallo: {type(e).__name__}: {e}")


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    XARM6_CFG.init_state.pos = (0.0, 0.0, args_cli.altura)
    sim_utils.GroundPlaneCfg().func("/World/defaultGroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)).func(
        "/World/Light", sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    robot = Articulation(cfg=XARM6_CFG)
    sim.reset()

    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    nombres = list(robot.data.body_names)
    idx = {n: i for i, n in enumerate(nombres)}
    izq, der = idx["left_finger"], idx["right_finger"]
    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()

    print("\n=== geometria de los dedos ===")
    print(f"base a z={args_cli.altura}, pinza durante el descenso = {args_cli.pinza}")
    cajas_usd(robot, izq, der)

    def paso(j2, pinza):
        tgt = q0.clone()
        tgt[:, jx["joint2"]] = j2
        tgt[:, jx["joint3"]] = J3
        tgt[:, jx["joint5"]] = -(j2 + J3)
        tgt[:, jx["drive_joint"]] = pinza
        robot.set_joint_position_target_index(target=tgt)
        robot.write_data_to_sim()
        sim.step()
        robot.update(dt)

    p = args_cli.pinza
    for _ in range(150):
        paso(0.0, p)
    for k in range(240):
        paso(0.8 * (k + 1) / 240, p)
    for _ in range(60):
        paso(0.8, p)

    estancado = None
    ultimo = None
    for k in range(300):
        j2 = 0.8 + 0.5 * (k + 1) / 300
        paso(j2, p)
        q = robot.data.joint_pos.torch[0].cpu()
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        err = abs(float(q[jx["joint2"]]) - j2)
        zd = float(min(pos[izq][2], pos[der][2]))
        tcp_x = float(0.5 * (pos[izq][0] + pos[der][0]))
        ultimo = (j2, err, zd, pos)
        if estancado is None and err > 0.02:
            estancado = (k, j2, err, zd, pos.clone())
        if (k + 1) % 20 == 0:
            print(f"[A] j2_obj={j2:.3f} j2={float(q[jx['joint2']]):.3f} err={err:.3f} z_dedos={zd:.4f} tcp_x={tcp_x:.3f} drive={float(q[jx['drive_joint']]):.3f}")

    if estancado is None:
        print(f"[A] NO se estanco (err maximo final {ultimo[1]:.3f}); z_dedos final = {ultimo[2]:.4f}")
        pos = ultimo[3]
    else:
        k, j2, err, zd, pos = estancado
        print(f"[A] primer paso con err>0.02: paso={k} j2_obj={j2:.3f} err={err:.3f} z_dedos={zd:.4f}")
    orden = sorted(range(len(nombres)), key=lambda i: float(pos[i][2]))
    print("[A] z de los cuerpos en ese instante (de menor a mayor): " + ", ".join(f"{nombres[i]}={float(pos[i][2]):.3f}" for i in orden))
    print("=== fin ===")


if __name__ == "__main__":
    main()
    simulation_app.close()
