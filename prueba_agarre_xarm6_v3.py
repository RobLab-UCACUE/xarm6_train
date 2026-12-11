"""Prueba de agarre v2: criterio de exito mas estricto y deteccion de choque en la bajada."""
import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba de agarre con un cubo (v2)")
parser.add_argument("--altura", type=float, default=0.2, help="altura z de la base en metros")
parser.add_argument("--lado", type=float, default=0.04, help="lado del cubo en metros")
parser.add_argument("--masa", type=float, default=0.05, help="masa del cubo en kg (provisional)")
parser.add_argument("--cubo_x", type=float, default=0.393, help="posicion x del cubo en metros")
parser.add_argument("--cubo_y", type=float, default=0.0, help="posicion y del cubo en metros")
parser.add_argument("--friccion", type=float, default=None, help="friccion estatica=dinamica del cubo (si se omite: sin material)")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso (para ver mas lento)")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta al terminar (Ctrl+C para salir)")
parser.add_argument("--registro", type=int, default=0, help="imprime una linea [R] cada N pasos (0 = no)")
parser.add_argument("--j2_fin", type=float, default=0.0, help="valor final de joint2 al subir (0.0 = pose de espera)")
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
UMBRAL_DESFASE = 0.015  # m, cambio maximo permitido del desfase cubo-tcp entre cerrada y elevada (elegido por Claude)
UMBRAL_Y = 0.02  # m, desvio maximo del tcp en y al final (elegido por Claude)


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
    material = None
    if args_cli.friccion is not None:
        try:
            Mat = sim_utils.RigidBodyMaterialCfg
        except AttributeError:
            from isaaclab.sim.spawners.materials import RigidBodyMaterialCfg as Mat
        material = Mat(static_friction=args_cli.friccion, dynamic_friction=args_cli.friccion)
        print(f"material del cubo: friccion estatica=dinamica={args_cli.friccion} (clase {Mat.__module__}.{Mat.__name__})")
    else:
        print("material del cubo: ninguno (physics_material=None; friccion de PhysX por defecto, valor desconocido)")
    cubo = RigidObject(
        cfg=RigidObjectCfg(
            prim_path="/World/Cubo",
            spawn=sim_utils.CuboidCfg(
                size=(L, L, L),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                mass_props=sim_utils.MassPropertiesCfg(mass=args_cli.masa),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.2, 0.2)),
                physics_material=material,
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(args_cli.cubo_x, args_cli.cubo_y, L / 2)),
        )
    )
    sim.reset()

    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    idx = {n: i for i, n in enumerate(robot.data.body_names)}
    izq, der = idx["left_finger"], idx["right_finger"]
    q0 = robot.data.default_joint_pos.torch.clone()
    dt = sim.get_physics_dt()

    estado = {"n": 0, "q_prev": None}
    nombres_brazo = [f"joint{i}" for i in range(1, 7)]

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
        estado["n"] += 1
        if args_cli.registro > 0 and estado["n"] % args_cli.registro == 0:
            q = robot.data.joint_pos.torch[0].cpu()
            j4 = float(q[jx["joint4"]])
            estado["j4_min"] = min(estado.get("j4_min", j4), j4)
            estado["j4_max"] = max(estado.get("j4_max", j4), j4)
            c = cubo.data.root_pos_w.torch[0].cpu()
            pos = robot.data.body_link_pos_w.torch[0].cpu()
            tcp = 0.5 * (pos[izq] + pos[der])
            vmax = 0.0
            if estado["q_prev"] is not None:
                vmax = float((q - estado["q_prev"]).abs().max()) / (dt * args_cli.registro)
            estado["q_prev"] = q.clone()
            arm = " ".join(f"{float(q[jx[n]]):+.2f}" for n in nombres_brazo)
            print(f"[R] paso={estado['n']:4d} j2obj={j2:.2f} pinza_obj={pinza:.2f} | j1..j6={arm} | drive={float(q[jx['drive_joint']]):.3f} | vmax={vmax:.2f} rad/s | cubo={fmt(c)} | tcp={fmt(tcp)}")
        if args_cli.pausa > 0:
            time.sleep(args_cli.pausa)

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
        return c, tcp

    print("\n=== prueba de agarre v2 ===")
    print(f"cubo: lado={L} m, masa={args_cli.masa} kg, x={args_cli.cubo_x}, y={args_cli.cubo_y}, base a z={args_cli.altura}")
    tramo(0.0, 0.0, 0.0, 0.0, 150)
    c_ini, _ = informe("espera")
    tramo(0.0, 0.8, 0.0, 0.0, 240)
    tramo(0.8, 0.8, 0.0, 0.0, 60)
    c_baj, _ = informe("bajado")
    desp = float((c_baj - c_ini).norm())
    print(f"desplaz_bajada = {desp:.4f} m (cuanto se movio el cubo durante la bajada, antes de cerrar)")
    tramo(0.8, 0.8, 0.0, 0.85, 90)
    tramo(0.8, 0.8, 0.85, 0.85, 90)
    c_cer, tcp_cer = informe("cerrada")
    off0 = c_cer - tcp_cer
    tramo(0.8, 0.4, 0.85, 0.85, 120)
    informe("sube 50%")
    tramo(0.4, args_cli.j2_fin, 0.85, 0.85, 120)
    tramo(args_cli.j2_fin, args_cli.j2_fin, 0.85, 0.85, 60)
    c_fin, tcp_fin = informe("elevada")
    if args_cli.registro > 0:
        print("[R] --- 300 pasos extra sosteniendo, para ver la deriva ---")
        tramo(args_cli.j2_fin, args_cli.j2_fin, 0.85, 0.85, 300)
        informe("deriva")
        print(f"[R] j4 minimo={estado['j4_min']:+.2f} maximo={estado['j4_max']:+.2f} (j2_fin={args_cli.j2_fin})")
    off1 = c_fin - tcp_fin
    cambio = float((off1 - off0).abs().max())
    y_tcp = abs(float(tcp_fin[1]))
    alto = float(c_fin[2]) > L / 2 + 0.04
    ok = alto and cambio < UMBRAL_DESFASE and y_tcp < UMBRAL_Y
    print(
        f"\nveredicto v2 = {'AGARRE NORMAL' if ok else 'NO NORMAL'} | cubo_alto={alto} | cambio_desfase={cambio:.4f} m "
        f"(umbral {UMBRAL_DESFASE}) | |y_tcp|={y_tcp:.4f} m (umbral {UMBRAL_Y})"
    )
    print("=== fin ===")
    if args_cli.esperar:
        print("ventana abierta, brazo sosteniendo el cubo. Ctrl+C en la terminal para salir.")
        while simulation_app.is_running():
            paso(args_cli.j2_fin, 0.85)
            time.sleep(0.02)


if __name__ == "__main__":
    main()
    simulation_app.close()
