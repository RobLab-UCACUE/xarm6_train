"""Que hace la politica segun el tipo de inicio (previo / reposo): pose final, inclinacion, distancia y cierre."""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Politica por tipo de inicio")
parser.add_argument("--politica", type=str, default="~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-17_17-49-09/exported/policy.pt")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=200)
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


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n = args_cli.num_envs
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    i_placa = list(robot.data.joint_names).index("placa_joint")
    en_previo = (robot.data.joint_pos.torch[:, 1] > 0.0).clone()
    pol = torch.jit.load(os.path.expanduser(args_cli.politica), map_location=u.device)
    pol.eval()
    print("\n[G] === politica por tipo de inicio ===")
    vivo = torch.ones(n, dtype=torch.bool, device=u.device)
    cerro = torch.zeros(n, dtype=torch.bool, device=u.device)
    a1 = None
    with torch.inference_mode():
        o = obs_pol(obs)
        for k in range(args_cli.pasos):
            a = pol(o)
            if k == 0:
                a1 = a.clone()
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            cerro |= (robot.data.joint_pos.torch[:, i_placa] > 0.0) & vivo
        q = ee.data.target_quat_w.torch[:, 0, :]
        eje = torch.tensor([0.0, 0.0, 1.0], device=u.device).expand(n, 3)
        incl = torch.rad2deg(torch.acos(torch.clamp(-quat_apply(q, eje)[:, 2], -1.0, 1.0)))
        d = tomate.data.root_pos_w.torch - ee.data.target_pos_w.torch[:, 0, :]
        dxy = torch.linalg.norm(d[:, :2], dim=1)
        dz = d[:, 2]
        for nombre, m in (("previo", en_previo), ("reposo", ~en_previo)):
            mv = m & vivo
            if int(mv.sum()) == 0:
                print(f"[G] {nombre}: n={int(m.sum())}, ninguno vivo al final")
                continue
            print(
                f"[G] {nombre}: n={int(m.sum())} vivos={int(mv.sum())} | inclinacion media {float(incl[mv].mean()):.1f} grados "
                f"(min {float(incl[mv].min()):.1f}, max {float(incl[mv].max()):.1f}) | dxy {100 * float(dxy[mv].mean()):.1f} cm "
                f"| dz tomate-punta {100 * float(dz[mv].mean()):+.1f} cm | placa cerro alguna vez: {int((cerro & m).sum())}"
            )
            print(f"[G]   accion del paso 1 (media brazo): {[round(float(x), 2) for x in a1[m, :6].mean(0)]}")
            print(f"[G]   accion final   (media brazo): {[round(float(x), 2) for x in a[mv, :6].mean(0)]}")
        print(f"[G] accion final: dispersion entre entornos (brazo): {[round(float(x), 3) for x in a[vivo, :6].std(0)]}")
        print("[G] ventana del cierre automatico: dxy < 1,5 cm y dz entre 0 y +3 cm (punta bajo el centro del tomate)")
    print("[G] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
