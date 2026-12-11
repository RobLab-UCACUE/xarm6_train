"""Camino real de joint4/joint6 (posiciones) frente a lo que ve la recompensa (joint_vel), con y sin ruido en la accion."""
import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Posiciones vs joint_vel")
parser.add_argument("--politica", type=str, default="~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-23_09-58-46/exported/policy.pt")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--sigma", type=float, default=0.025, help="ruido gaussiano sobre las 6 acciones del brazo")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"
G = 180.0 / math.pi


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[V] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    dt = float(u.step_dt)
    robot = u.scene["robot"]
    nombres = list(robot.data.joint_names)
    idx = [nombres.index("joint4"), nombres.index("joint6")]
    pol = torch.jit.load(ruta, map_location=dev)
    pol.eval()

    print(f"\n[V] === joint4+joint6: posiciones vs joint_vel (step_dt {dt} s, {T} pasos) ===")
    print("[V] modo | ventana | media sum|dq|/dt por posiciones (rad/s) | media sum|joint_vel| (rad/s) | razon pos/vel | camino por posiciones (grados) | max |joint_vel| (rad/s)")
    with torch.inference_mode():
        for nombre, sig in (("determinista", 0.0), (f"ruido sigma={args_cli.sigma}", args_cli.sigma)):
            obs, _ = env.reset()
            o = obs_pol(obs)
            vivo = torch.ones(n, dtype=torch.bool, device=dev)
            q = torch.zeros(n, T + 1, 2, device=dev)
            vel = torch.zeros(n, T, 2, device=dev)
            valid = torch.zeros(n, T + 1, dtype=torch.bool, device=dev)
            q[:, 0] = robot.data.joint_pos.torch[:, idx]
            valid[:, 0] = True
            for t in range(T):
                a = pol(o).clone()
                if sig > 0.0:
                    a[:, :6] += sig * torch.randn_like(a[:, :6])
                obs, rew, term, trunc, _ = env.step(a)
                o = obs_pol(obs)
                vivo &= ~(term | trunc)
                q[:, t + 1] = robot.data.joint_pos.torch[:, idx]
                vel[:, t] = robot.data.joint_vel.torch[:, idx]
                valid[:, t + 1] = vivo
            ok = valid[:, 1:] & valid[:, :-1]
            dq = (q[:, 1:] - q[:, :-1]).abs().sum(-1)  # rad por paso, suma de los dos joints
            sv = vel.abs().sum(-1)  # rad/s, suma de los dos joints
            for nom_v, sl in (("todo", slice(0, T)), ("primeros 20", slice(0, 20)), ("pasos 20-60", slice(20, 60))):
                m = ok[:, sl]
                pasos = m.sum(1).clamp(min=1)
                pos = ((dq[:, sl] * m).sum(1) / (pasos * dt)).mean()
                vl = ((sv[:, sl] * m).sum(1) / pasos).mean()
                cam = ((dq[:, sl] * m).sum(1)).mean() * G
                mx = (sv[:, sl] * m).max()
                print(f"[V] {nombre} | {nom_v} | {float(pos):.4f} | {float(vl):.4f} | {float(pos) / max(float(vl), 1e-9):.2f} | {float(cam):.1f} | {float(mx):.3f}")
    print("[V] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
