"""Prueba del entorno Xarm6-Lift-Cubo-v0 con acciones cero (sin entrenar)."""
import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba del entorno xArm6 con acciones cero")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--pasos", type=int, default=150, help="pasos de control (50 Hz)")
parser.add_argument("--accion_pinza", type=float, default=0.0, help="valor de la accion de la pinza (probar 0, 1 y -1)")
parser.add_argument("--accion_j4", type=float, default=0.0, help="accion de joint4 (p. ej. 7 lo empuja mas alla de pi)")
parser.add_argument("--acciones", type=str, default=None, help="7 acciones separadas por comas, p. ej. 0,0,0,1,0,0,0")
parser.add_argument("--escala_ganancias", type=float, default=None, help="multiplica rigidez y amortiguamiento del brazo (valores del USD)")
parser.add_argument("--dt", type=float, default=None, help="paso de fisica en segundos (por defecto el del entorno: 0.01)")
parser.add_argument("--esfuerzo_x", type=float, default=None, help="multiplica los limites de esfuerzo del brazo (valores del USD)")
parser.add_argument("--limite_j4", type=float, default=None, help="solo para pruebas: cambia el limite de la terminacion joint4_giro a (-L, L)")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta al terminar")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Lift-Cubo-v0"


def main():
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=args_cli.num_envs)
    if args_cli.dt is not None:
        cfg.sim.dt = args_cli.dt
        cfg.sim.render_interval = cfg.decimation
    if args_cli.escala_ganancias is not None or args_cli.esfuerzo_x is not None:
        from isaaclab.actuators import ImplicitActuatorCfg

        S = 1.0 if args_cli.escala_ganancias is None else args_cli.escala_ganancias
        F = 1.0 if args_cli.esfuerzo_x is None else args_cli.esfuerzo_x
        E = {"joint1": 50.0, "joint2": 50.0, "joint3": 32.0, "joint4": 32.0, "joint5": 32.0, "joint6": 20.0}
        K = {"joint1": 4199.68, "joint2": 6550.37, "joint3": 5459.17, "joint4": 16218.14, "joint5": 559.41, "joint6": 119.07}
        C = {"joint1": 1.680, "joint2": 2.620, "joint3": 2.184, "joint4": 6.487, "joint5": 0.224, "joint6": 0.048}
        cfg.scene.robot.actuators = {
            "brazo": ImplicitActuatorCfg(
                joint_names_expr=["joint[1-6]"],
                stiffness={n: v * S for n, v in K.items()},
                damping={n: v * S for n, v in C.items()},
                effort_limit_sim={n: v * F for n, v in E.items()},
            ),
            "pinza": ImplicitActuatorCfg(
                joint_names_expr=["drive_joint", ".*_knuckle_joint", ".*_finger_joint"], stiffness=None, damping=None
            ),
        }
    print(f"[V] dt={cfg.sim.dt} escala_ganancias={args_cli.escala_ganancias} esfuerzo_x={args_cli.esfuerzo_x}")
    if args_cli.limite_j4 is not None:
        cfg.terminations.joint4_giro.params["bounds"] = (-args_cli.limite_j4, args_cli.limite_j4)
        print(f"[V] limite joint4_giro = +-{args_cli.limite_j4}")
    env = gym.make(TAREA, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    dim = env.action_space.shape[-1]
    robot, cubo, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    q0 = robot.data.default_joint_pos.torch.clone()
    acc = torch.zeros(u.num_envs, dim, device=u.device)
    acc[:, -1] = args_cli.accion_pinza
    acc[:, 3] = args_cli.accion_j4
    if args_cli.acciones:
        acc[:] = torch.tensor([float(x) for x in args_cli.acciones.split(",")], device=u.device)
    print("\n[V] === entorno xArm6 con acciones cero ===")
    print(f"[V] envs={u.num_envs} dim_accion={dim} obs_policy={tuple(obs['policy'].shape)} accion_pinza={args_cli.accion_pinza}")

    def informe(etiqueta, rew=None, term=None):
        q = robot.data.joint_pos.torch[0].cpu()
        c = cubo.data.root_pos_w.torch[0].cpu()
        e = ee.data.target_pos_w.torch[0, 0].cpu()
        desv = float((q[:6] - q0[0, :6].cpu()).abs().max())
        extra = "" if rew is None else f" | rew={float(rew[0]):.4f} | fin_episodio={bool(term[0])}"
        print(
            f"[V] {etiqueta:<9} | cubo=({float(c[0]):.4f}, {float(c[1]):.4f}, {float(c[2]):.4f}) "
            f"| ee=({float(e[0]):.3f}, {float(e[1]):.3f}, {float(e[2]):.3f}) | desv_brazo={desv:.5f} "
            f"| q_brazo={[round(float(x), 3) for x in q[:6]]} | drive={float(q[jx['drive_joint']]):.3f}{extra}"
        )

    informe("reset")
    j4_prev = 0.0
    n_fin = 0
    for k in range(args_cli.pasos):
        obs, rew, terminated, truncated, info = env.step(acc)
        if args_cli.pausa > 0:
            time.sleep(args_cli.pausa)
        if bool((terminated | truncated)[0]):
            n_fin += 1
            print(f"[V] FIN de episodio (env 0) en paso {k + 1}: terminated={bool(terminated[0])} truncated={bool(truncated[0])} | j4 del paso anterior={j4_prev:.3f}")
        j4_prev = float(robot.data.joint_pos.torch[0, jx["joint4"]])
        if k + 1 in (5, 10, 25, 50, args_cli.pasos):
            informe(f"paso {k + 1}", rew, terminated | truncated)
    print(f"[V] episodios terminados en env 0: {n_fin}")
    print("[V] === fin ===")
    if args_cli.esperar:
        print("[V] ventana abierta. Ctrl+C en la terminal para salir.")
        while simulation_app.is_running():
            env.step(acc)
            time.sleep(0.02)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
