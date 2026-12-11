"""Prueba forzada: la politica actual con la accion de joint4 y/o joint6 puesta a 0 (acciones relativas: 0 = quieto)."""
import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Muneca forzada a 0")
parser.add_argument("--politica", type=str, default="~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-19_12-28-32/exported/policy.pt")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from isaaclab.utils.math import quat_apply
from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"
G = 180.0 / math.pi
# columnas de accion del brazo: joint1..joint6 = 0..5
MODOS = [("normal", []), ("joint6=0", [5]), ("joint4=0", [3]), ("joint4=joint6=0", [3, 5])]
UMBRAL_LIFT = 0.05  # m, criterio arbitrario de "levantado" (solo para contar)


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[F] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    nombres = list(robot.data.joint_names)
    i4, i6 = nombres.index("joint4"), nombres.index("joint6")
    pol = torch.jit.load(ruta, map_location=dev)
    pol.eval()
    ex = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
    ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)

    print("\n[F] === muneca forzada (la politica NO fue entrenada asi) ===")
    print(f"[F] 'levantado' = altura final del tomate > {100 * UMBRAL_LIFT:.0f} cm (criterio arbitrario de este script)")
    print("[F] modo | vivos | lift max medio/min (cm) | lift final medio/min (cm) | levantados | inclinacion final (grados) | q4 rango | q6 rango | q6 camino | yaw neto")
    with torch.inference_mode():
        for nombre, forzar in MODOS:
            obs, _ = env.reset()
            o = obs_pol(obs)
            z0 = tomate.data.root_pos_w.torch[:, 2].clone()
            vivo = torch.ones(n, dtype=torch.bool, device=dev)
            q = torch.zeros(n, T + 1, 2, device=dev)
            yaw = torch.zeros(n, T + 1, device=dev)
            lift = torch.zeros(n, T + 1, device=dev)
            incl = torch.zeros(n, T + 1, device=dev)
            valid = torch.zeros(n, T + 1, dtype=torch.bool, device=dev)

            def estado(t):
                jp = robot.data.joint_pos.torch
                q[:, t, 0] = jp[:, i4]
                q[:, t, 1] = jp[:, i6]
                qe = ee.data.target_quat_w.torch[:, 0, :]
                vx = quat_apply(qe, ex)
                yaw[:, t] = torch.atan2(vx[:, 1], vx[:, 0])
                vz = quat_apply(qe, ez)
                incl[:, t] = torch.rad2deg(torch.acos(torch.clamp(-vz[:, 2], -1.0, 1.0)))
                lift[:, t] = tomate.data.root_pos_w.torch[:, 2] - z0

            estado(0)
            valid[:, 0] = True
            for t in range(T):
                a = pol(o).clone()
                for c in forzar:
                    a[:, c] = 0.0
                obs, rew, term, trunc, _ = env.step(a)
                o = obs_pol(obs)
                vivo &= ~(term | trunc)
                estado(t + 1)
                valid[:, t + 1] = vivo

            idx_fin = valid.long().cumsum(1).argmax(1)[:, None]
            lmax = torch.where(valid, lift, torch.full_like(lift, -1e9)).max(1).values
            lfin = lift.gather(1, idx_fin)[:, 0]
            ifin = incl.gather(1, idx_fin)[:, 0]
            ok = valid[:, 1:] & valid[:, :-1]
            dq6 = (q[:, 1:, 1] - q[:, :-1, 1]) * G
            dy = yaw[:, 1:] - yaw[:, :-1]
            dy = torch.atan2(torch.sin(dy), torch.cos(dy)) * G
            camino6 = (dq6.abs() * ok).sum(1)
            yawn = (dy * ok).sum(1)

            def rng(j):
                qj = q[..., j] * G
                mn = float(torch.where(valid, qj, torch.full_like(qj, 1e9)).min())
                mx = float(torch.where(valid, qj, torch.full_like(qj, -1e9)).max())
                return f"[{mn:+.1f},{mx:+.1f}]"

            print(
                f"[F] {nombre} | {int(valid[:, -1].sum())}/{n} | {100 * float(lmax.mean()):.1f}/{100 * float(lmax.min()):.1f} | "
                f"{100 * float(lfin.mean()):.1f}/{100 * float(lfin.min()):.1f} | {int((lfin > UMBRAL_LIFT).sum())}/{n} | "
                f"{float(ifin.mean()):.1f} | {rng(0)} | {rng(1)} | {float(camino6.mean()):.1f} | {float(yawn.mean()):+.1f}"
            )
    print("[F] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
