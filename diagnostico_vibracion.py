"""Diagnostico de vibracion: fase A = politica exportada; fase B = ultima accion congelada."""
import argparse
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Politica vs accion congelada")
parser.add_argument("--politica", type=str, default="~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-17_14-20-22/exported/policy.pt")
parser.add_argument("--pasos_politica", type=int, default=150)
parser.add_argument("--pasos_congelado", type=int, default=100)
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso (para verlo en Newton)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"
UMBRAL_V = 0.05  # rad/s: por debajo no se cuenta el cambio de signo


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=1)
    cfg.episode_length_s = 20.0  # solo para la prueba: que no se reinicie a los 5 s
    escala = float(cfg.actions.arm_action.scale)
    env = gym.make(TAREA, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    q_def = robot.data.default_joint_pos.torch[0, :6].clone()
    pol = torch.jit.load(os.path.expanduser(args_cli.politica), map_location=u.device)
    pol.eval()
    print("\n[D] === diagnostico de vibracion ===")
    print(f"[D] escala brazo={escala} | obs={tuple(obs_pol(obs).shape)} | joints={robot.data.joint_names[:6]}")

    stats = {"A": {"da": [], "v": [], "flips": torch.zeros(6), "n": 0}, "B": {"da": [], "v": [], "flips": torch.zeros(6), "n": 0}}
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
                    print(f"[D] --- congelo la accion en el paso {paso}: {[round(float(x), 3) for x in a_cong[0]]}")
                a = a_cong
            obs, rew, term, trunc, info = env.step(a)
            o = obs_pol(obs)
            if args_cli.pausa > 0:
                time.sleep(args_cli.pausa)
            v = robot.data.joint_vel.torch[0, :6].cpu()
            q = robot.data.joint_pos.torch[0, :6]
            err = (q_def + escala * a[0, :6] - q).abs().max().item()
            da = 0.0 if prev_a is None else (a - prev_a)[0, :6].abs().max().item()
            s = stats[fase]
            s["da"].append(da)
            s["v"].append(v.abs().max().item())
            s["n"] += 1
            if prev_v is not None:
                s["flips"] += ((torch.sign(v) != torch.sign(prev_v)) & (v.abs() > UMBRAL_V) & (prev_v.abs() > UMBRAL_V)).float()
            prev_a, prev_v = a.clone(), v.clone()
            if paso % 10 == 0 or paso == total - 1:
                d = (tomate.data.root_pos_w.torch[0] - ee.data.target_pos_w.torch[0, 0]).norm().item()
                fin = bool(term[0] | trunc[0])
                print(
                    f"[D] {paso:3d} {fase} | a_brazo={[round(float(x), 2) for x in a[0, :6]]} pinza={float(a[0, 6]):+.2f} "
                    f"| max|da|={da:.3f} | max|v|={s['v'][-1]:.3f} rad/s | err_obj={err:.3f} rad | d_ee_tomate={d:.3f} m "
                    f"| z_tomate={tomate.data.root_pos_w.torch[0, 2].item():.3f} | fin={fin}"
                )
    for f in ("A", "B"):
        s = stats[f]
        if s["n"] == 0:
            continue
        seg = s["n"] * 0.02
        print(
            f"[D] RESUMEN fase {f} ({s['n']} pasos, {seg:.1f} s): media max|da|={sum(s['da']) / len(s['da']):.3f} "
            f"| media max|v|={sum(s['v']) / len(s['v']):.3f} rad/s | cambios de signo por joint={[int(x) for x in s['flips']]} "
            f"(~{[round(float(x) / 2 / seg, 1) for x in s['flips']]} Hz)"
        )
    print("[D] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
