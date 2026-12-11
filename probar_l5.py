"""Prueba L5 (empezar en la pose de agarre con la pinza abierta): modos mantener / cero / politica."""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba de la liga L5")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=100)
parser.add_argument("--politica", type=str, default="")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n = args_cli.num_envs
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    escala = float(cfg.actions.arm_action.scale)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    robot, tomate = u.scene["robot"], u.scene["object"]
    i_placa = list(robot.data.joint_names).index("placa_joint")
    q_def = robot.data.default_joint_pos.torch[:, :6].clone()
    pol = None
    modos = ["mantener", "cero"]
    if args_cli.politica:
        pol = torch.jit.load(os.path.expanduser(args_cli.politica), map_location=u.device)
        pol.eval()
        modos.append("politica")
    print("\n[L5] === prueba de la liga L5 ===")
    with torch.inference_mode():
        for modo in modos:
            obs, _ = env.reset()
            q0 = robot.data.joint_pos.torch[:, :6].clone()
            grupos = {"agarre (L5)": q0[:, 1] > 0.4, "previo (L2)": (q0[:, 1] > 0.0) & (q0[:, 1] <= 0.4), "reposo": q0[:, 1] <= 0.0}
            c0 = tomate.data.root_pos_w.torch.clone()
            acc = torch.zeros(n, 7, device=u.device)
            if modo == "mantener":
                acc[:, :6] = (q0 - q_def) / escala
            paso_cierre = torch.full((n,), -1, device=u.device)
            dxy_max = torch.zeros(n, device=u.device)
            z_max = c0[:, 2].clone()
            fin = torch.zeros(n, dtype=torch.bool, device=u.device)
            for k in range(args_cli.pasos):
                if modo == "politica":
                    acc = pol(obs_pol(obs))
                obs, _, term, trunc, _ = env.step(acc)
                vivo = ~fin
                placa = robot.data.joint_pos.torch[:, i_placa]
                nuevo = (placa > 0.0) & (paso_cierre < 0) & vivo
                paso_cierre = torch.where(nuevo, torch.full_like(paso_cierre, k + 1), paso_cierre)
                c = tomate.data.root_pos_w.torch
                dxy_max = torch.where(vivo, torch.maximum(dxy_max, torch.linalg.norm(c[:, :2] - c0[:, :2], dim=1)), dxy_max)
                z_max = torch.where(vivo, torch.maximum(z_max, c[:, 2]), z_max)
                fin = fin | term | trunc
            sigue_cerrada = robot.data.joint_pos.torch[:, i_placa] > 0.0
            for nombre, m in grupos.items():
                if int(m.sum()) == 0:
                    print(f"[L5] modo={modo} | {nombre}: 0 entornos")
                    continue
                cerr = m & (paso_cierre > 0)
                paso_medio = float(paso_cierre[cerr].float().mean()) if int(cerr.sum()) > 0 else float("nan")
                print(
                    f"[L5] modo={modo:<8} | {nombre:<12} n={int(m.sum()):2d} | cerraron {int(cerr.sum()):2d} (paso {paso_medio:.1f}) "
                    f"| cerrada al final {int((m & sigue_cerrada & ~fin).sum()):2d} | tomate horiz. max: media {100 * float(dxy_max[m].mean()):.1f} cm "
                    f"| z max media {float(z_max[m].mean()):.3f} (0,122 reposo; 0,162 levantado) | fin {int(fin[m].sum())}"
                )
    print("[L5] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
