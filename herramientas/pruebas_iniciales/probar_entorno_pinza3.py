"""Prueba del entorno Xarm6-Pinza3-Tomate-v0 con acciones fijas (sin entrenar)."""
import argparse
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba del entorno xArm6 + pinza v2 con acciones fijas")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--pasos", type=int, default=150, help="pasos de control (50 Hz)")
parser.add_argument("--accion_pinza", type=float, default=0.0, help="accion de la pinza (negativa cierra; 0 y positiva abren)")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta al terminar")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"


def main():
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(TAREA, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    dim = env.action_space.shape[-1]
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    q0 = robot.data.default_joint_pos.torch.clone()
    acc = torch.zeros(u.num_envs, dim, device=u.device)
    acc[:, -1] = args_cli.accion_pinza
    print("\n[V] === entorno xArm6 + pinza v2 con acciones fijas ===")
    print(f"[V] envs={u.num_envs} dim_accion={dim} obs_policy={tuple(obs['policy'].shape)} accion_pinza={args_cli.accion_pinza}")
    print("[V] articulaciones:", list(robot.data.joint_names))
    print("[V] cuerpos:", list(robot.data.body_names))

    def informe(etiqueta, rew=None, term=None):
        q = robot.data.joint_pos.torch[0].cpu()
        c = tomate.data.root_pos_w.torch[0].cpu()
        e = ee.data.target_pos_w.torch[0, 0].cpu()
        desv = float((q[:6] - q0[0, :6].cpu()).abs().max())
        dedos = [round(float(q[jx[f"dedo{i}_joint"]]), 3) for i in (1, 2, 3)]
        extra = "" if rew is None else f" | rew={float(rew[0]):.4f} | fin_episodio={bool(term[0])}"
        print(
            f"[V] {etiqueta:<9} | tomate=({float(c[0]):.4f}, {float(c[1]):.4f}, {float(c[2]):.4f}) "
            f"| ee=({float(e[0]):.3f}, {float(e[1]):.3f}, {float(e[2]):.3f}) | desv_brazo={desv:.5f} "
            f"| placa={1000 * float(q[jx['placa_joint']]):.1f} mm | dedos={dedos}{extra}"
        )

    informe("reset")
    for k in range(args_cli.pasos):
        obs, rew, terminated, truncated, info = env.step(acc)
        if args_cli.pausa > 0:
            time.sleep(args_cli.pausa)
        if k + 1 in (10, 50, args_cli.pasos):
            informe(f"paso {k + 1}", rew, terminated | truncated)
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
