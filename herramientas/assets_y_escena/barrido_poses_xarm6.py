"""Barrido de poses del xArm6 en Isaac Lab (v3.0.0-beta2): pinza hacia abajo. Sin entrenar."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Barrido de poses del xArm6")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base en metros")
parser.add_argument("--pasos", type=int, default=90, help="pasos de fisica por pose")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math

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


def rotar(q, v):
    """Rota el vector v con el cuaternion q = (x, y, z, w)."""
    qv = q[:3]
    w = q[3]
    t = 2.0 * torch.linalg.cross(qv, v)
    return v + w * t + torch.linalg.cross(qv, t)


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
    idx = {n: i for i, n in enumerate(robot.data.body_names)}
    gb, izq, der = idx["xarm_gripper_base_link"], idx["left_finger"], idx["right_finger"]
    q0 = robot.data.default_joint_pos.torch.clone()
    lim = robot.data.joint_pos_limits.torch[0].cpu()
    dt = sim.get_physics_dt()
    ez = torch.tensor([0.0, 0.0, 1.0])

    def ir_a(j2, j3, j5):
        tgt = q0.clone()
        tgt[:, jx["joint2"]] = j2
        tgt[:, jx["joint3"]] = j3
        tgt[:, jx["joint5"]] = j5
        for _ in range(args_cli.pasos):
            robot.set_joint_position_target_index(target=tgt)
            robot.write_data_to_sim()
            sim.step()
            robot.update(dt)
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        quat = robot.data.body_link_quat_w.torch[0].cpu()
        base = robot.data.root_link_pos_w.torch[0].cpu()
        q = robot.data.joint_pos.torch[0].cpu()
        v = rotar(quat[gb], ez)
        medio = 0.5 * (pos[izq] + pos[der])
        return {
            "err": float((q[:6] - tgt[0, :6].cpu()).abs().max()),
            "tcp": medio - base,
            "phi": math.atan2(float(v[0]), -float(v[2])),
            "z_dedos": float(min(pos[izq][2], pos[der][2])),
            "z_min": float(pos[:, 2].min()),
        }

    print("\n=== barrido de poses ===")
    r0 = ir_a(0.0, 0.0, 0.0)
    phi0 = r0["phi"]
    print(f"pose cero: phi={phi0:+.4f} rad (0 = pinza hacia abajo; positivo = inclinada hacia +x)")

    print("\n--- Fase A: sentido de giro de cada articulacion ---")
    signos = {}
    for nombre, valor, args in (
        ("joint2", 0.3, (0.3, 0.0, 0.0)),
        ("joint3", -0.3, (0.0, -0.3, 0.0)),
        ("joint5", 0.3, (0.0, 0.0, 0.3)),
    ):
        ir_a(0.0, 0.0, 0.0)
        r = ir_a(*args)
        d = r["phi"] - phi0
        signos[nombre] = 1.0 if d / valor > 0 else -1.0
        aviso = "" if abs(abs(d) - 0.3) < 0.05 else "  <-- AVISO: no es +-0.3, la hipotesis de ejes paralelos no se cumple"
        print(f"{nombre} {valor:+.1f} rad -> cambio de phi {d:+.4f} rad (signo {signos[nombre]:+.0f}){aviso}")
    s2, s3, s5 = signos["joint2"], signos["joint3"], signos["joint5"]

    print("\n--- Fase B: rejilla (joint5 calculado para mantener la pinza hacia abajo) ---")
    resultados = []
    omitidas = 0
    for j2 in [round(-0.6 + 0.2 * k, 2) for k in range(9)]:
        for j3 in [-2.0, -1.6, -1.2, -0.8, -0.4, 0.0]:
            j5 = -(s2 * j2 + s3 * j3) / s5
            if not (float(lim[jx["joint5"], 0]) <= j5 <= float(lim[jx["joint5"], 1])):
                omitidas += 1
                continue
            resultados.append((j2, j3, j5, ir_a(j2, j3, j5)))
    resultados.sort(key=lambda t: float(t[3]["tcp"][0]))
    print(f"poses probadas: {len(resultados)}; omitidas por limite de joint5: {omitidas}")
    print("ordenadas por alcance x. tcp = punto medio de los marcos de los dedos, relativo al origen del robot")
    print("j2 | j3 | j5 | err_max | tcp x, y, z | phi | z_dedos_mundo | z_min_cuerpos_mundo")
    for j2, j3, j5, r in resultados:
        t = r["tcp"]
        print(
            f"{j2:5.2f} | {j3:5.2f} | {j5:5.2f} | err={r['err']:.3f} | "
            f"tcp=({float(t[0]):.3f}, {float(t[1]):.3f}, {float(t[2]):.3f}) | phi={r['phi'] - phi0:+.3f} | "
            f"z_dedos={r['z_dedos']:.3f} | z_min={r['z_min']:.3f}"
        )
    print("\n=== fin ===")


if __name__ == "__main__":
    main()
    simulation_app.close()
