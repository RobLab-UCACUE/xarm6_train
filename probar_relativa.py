"""Prueba de la accion relativa del brazo: deriva con accion 0 (gravedad) y avance por paso con accion 1."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Prueba de la accion relativa")
parser.add_argument("--num_envs", type=int, default=64)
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
    n = args_cli.num_envs
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    print(f"\n[R] === prueba accion relativa === tipo={type(cfg.actions.arm_action).__name__} scale={cfg.actions.arm_action.scale}")
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    robot, tomate = u.scene["robot"], u.scene["object"]
    i_placa = list(robot.data.joint_names).index("placa_joint")
    with torch.inference_mode():
        # Modo 1: accion 0 durante 100 pasos
        env.reset()
        q0 = robot.data.joint_pos.torch[:, :6].clone()
        grupos = {"agarre (L5)": q0[:, 1] > 0.4, "previo (L2)": (q0[:, 1] > 0.0) & (q0[:, 1] <= 0.4), "reposo": q0[:, 1] <= 0.0}
        c0 = tomate.data.root_pos_w.torch.clone()
        acc = torch.zeros(n, 7, device=u.device)
        deriva_max = torch.zeros(n, device=u.device)
        dxy_max = torch.zeros(n, device=u.device)
        fin = torch.zeros(n, dtype=torch.bool, device=u.device)
        for k in range(100):
            _, _, term, trunc, _ = env.step(acc)
            vivo = ~fin
            q = robot.data.joint_pos.torch[:, :6]
            deriva_max = torch.where(vivo, torch.maximum(deriva_max, (q - q0).abs().max(dim=1).values), deriva_max)
            c = tomate.data.root_pos_w.torch
            dxy_max = torch.where(vivo, torch.maximum(dxy_max, torch.linalg.norm(c[:, :2] - c0[:, :2], dim=1)), dxy_max)
            fin = fin | term | trunc
        dq2 = robot.data.joint_pos.torch[:, 1] - q0[:, 1]
        cerrada = robot.data.joint_pos.torch[:, i_placa] > 0.0
        zt = tomate.data.root_pos_w.torch[:, 2]
        for nombre, m in grupos.items():
            if int(m.sum()) == 0:
                continue
            print(
                f"[R] cero 100 pasos | {nombre:<12} n={int(m.sum()):2d} | deriva max articulaciones {float(deriva_max[m].mean()):.4f} rad "
                f"| joint2 final-inicial {float(dq2[m].mean()):+.4f} rad | pinza cerrada al final {int((cerrada & m).sum())} "
                f"| tomate horiz. max {100 * float(dxy_max[m].mean()):.1f} cm, z final {float(zt[m].mean()):.3f} | fin {int(fin[m].sum())}"
            )
        # Modo 2: accion +1 en joint2 durante 10 pasos y luego 0 durante 10
        env.reset()
        q0 = robot.data.joint_pos.torch[:, :6].clone()
        acc = torch.zeros(n, 7, device=u.device)
        acc[:, 1] = 1.0
        for k in range(10):
            env.step(acc)
        q10 = robot.data.joint_pos.torch[:, 1].clone()
        acc[:, 1] = 0.0
        for k in range(10):
            env.step(acc)
        q20 = robot.data.joint_pos.torch[:, 1]
        print(
            f"[R] joint2+1 | avance medio por paso {float((q10 - q0[:, 1]).mean()) / 10:.4f} rad (esperado ~0,05) "
            f"| deriva en los 10 pasos siguientes con accion 0: {float((q20 - q10).mean()):+.4f} rad"
        )
    print("[R] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
