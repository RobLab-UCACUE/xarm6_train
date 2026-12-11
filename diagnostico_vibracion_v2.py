"""Diagnostico v2: velocidad de TODAS las articulaciones (brazo + pinza). Fase A = politica, fase B = accion congelada."""
import argparse
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Que articulacion vibra")
parser.add_argument("--politica", type=str, default="~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-17_16-25-23/exported/policy.pt")
parser.add_argument("--pasos_politica", type=int, default=150)
parser.add_argument("--pasos_congelado", type=int, default=100)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"
UMBRAL_V = 0.05  # rad/s (o m/s en la placa)


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=1)
    cfg.episode_length_s = 20.0
    env = gym.make(TAREA, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    nombres = list(robot.data.joint_names)
    n = len(nombres)
    i_placa = nombres.index("placa_joint")
    pol = torch.jit.load(os.path.expanduser(args_cli.politica), map_location=u.device)
    pol.eval()
    print("\n[D] === diagnostico v2: todas las articulaciones ===")
    print(f"[D] articulaciones ({n}): {nombres}")

    st = {f: {"v2": torch.zeros(n), "flips": torch.zeros(n), "n": 0, "da": 0.0} for f in ("A", "B")}
    total = args_cli.pasos_politica + args_cli.pasos_congelado
    prev_a, prev_v, a_cong = None, None, None
    with torch.inference_mode():
        o = obs_pol(obs)
        for paso in range(total):
            fase = "A" if paso < args_cli.pasos_politica else "B"
            if fase == "A":
                a = pol(o)
            else:
                if a_cong is None:
                    a_cong = a.clone()
                    print(f"[D] --- congelo la accion en el paso {paso}")
                a = a_cong
            obs, rew, term, trunc, info = env.step(a)
            o = obs_pol(obs)
            v = robot.data.joint_vel.torch[0].cpu()
            s = st[fase]
            s["v2"] += v ** 2
            s["n"] += 1
            if prev_a is not None:
                s["da"] += (a - prev_a)[0].abs().max().item()
            if prev_v is not None:
                s["flips"] += ((torch.sign(v) != torch.sign(prev_v)) & (v.abs() > UMBRAL_V) & (prev_v.abs() > UMBRAL_V)).float()
            prev_a, prev_v = a.clone(), v.clone()
            if paso % 10 == 0 or paso == total - 1:
                d = (tomate.data.root_pos_w.torch[0] - ee.data.target_pos_w.torch[0, 0]).norm().item()
                top = torch.argsort(v.abs(), descending=True)[:3]
                rapidas = ", ".join(f"{nombres[int(i)]}={float(v[i]):+.2f}" for i in top)
                placa = 1000 * robot.data.joint_pos.torch[0, i_placa].item()
                print(f"[D] {paso:3d} {fase} | pinza_acc={float(a[0, 6]):+.2f} placa={placa:+.1f} mm | d_ee_tomate={d:.3f} m | mas rapidas: {rapidas}")
    for f in ("A", "B"):
        s = st[f]
        seg = s["n"] * 0.02
        print(f"[D] RESUMEN fase {f} ({s['n']} pasos): media max|da|={s['da'] / max(s['n'] - 1, 1):.3f} | suma media v^2 (lo que penaliza joint_vel?) = {float(s['v2'].sum()) / s['n']:.2f}")
        for i in range(n):
            print(f"[D]    {nombres[i]:<14} media v^2={float(s['v2'][i]) / s['n']:8.3f} | cambios de signo={int(s['flips'][i]):3d} (~{float(s['flips'][i]) / 2 / seg:.1f} Hz)")
    print("[D] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
