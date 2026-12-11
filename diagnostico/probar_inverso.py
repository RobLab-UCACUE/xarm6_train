"""Prueba del evento empezar_sobre_tomate: tras env.reset() mide donde queda la punta respecto al tomate; luego 10 pasos con accion 0."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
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
T = lambda a: a.torch if hasattr(a, "torch") else a


def main():
    n = args_cli.num_envs
    print(f"[I] XARM_ANILLO={os.environ.get('XARM_ANILLO')} XARM_INVERSO_PROB={os.environ.get('XARM_INVERSO_PROB')}")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    robot, tomate = u.scene["robot"], u.scene["object"]
    with torch.inference_mode():
        env.reset()
        base = T(robot.data.root_pos_w)[:, :2]
        tp = T(tomate.data.root_pos_w)
        xy = tp[:, :2] - base
        r = torch.linalg.norm(xy, dim=1)
        j1 = T(robot.data.joint_pos)[:, 0]
        e_q1 = (j1 - torch.atan2(xy[:, 1], xy[:, 0])).abs()
        print(f"[I] tomate r {r.min():.3f}..{r.max():.3f} | error |joint1 - atan2(y,x)|: mediana {e_q1.median():.4f} max {e_q1.max():.4f} rad")
        try:
            ee = T(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            dxy = torch.linalg.norm(ee[:, :2] - tp[:, :2], dim=1)
            dz = ee[:, 2] - tp[:, 2]
            sobre = (dxy < 0.02) & ((dz - 0.095).abs() < 0.03)
            print(f"[I] punta-tomate horizontal (cm): mediana {100*dxy.median():.1f} max {100*dxy.max():.1f} | dz (cm): mediana {100*dz.median():.1f} min {100*dz.min():.1f} max {100*dz.max():.1f}")
            print(f"[I] envs con la punta sobre el tomate (dxy<2 cm y dz 6.5..12.5 cm): {int(sobre.sum())}/{n}")
        except Exception as e:
            print("[I] no pude leer ee_frame:", repr(e))
        tp0 = tp.clone()
        acc = torch.zeros(n, u.action_manager.total_action_dim, device=u.device)
        fin = 0
        for _ in range(10):
            _, _, term, trunc, _ = env.step(acc)
            fin += int((term | trunc).sum())
        mov = torch.linalg.norm(T(tomate.data.root_pos_w)[:, :2] - tp0[:, :2], dim=1)
        print(f"[I] 10 pasos con accion 0: fines de episodio {fin} | tomate se mueve (cm): max {100*mov.max():.2f}")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
