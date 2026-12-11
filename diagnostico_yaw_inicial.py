"""Si joint6 empieza en otro angulo: a que yaw/q6 cierra la politica (objetivo real o deriva)."""
import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Yaw al cerrar segun q6 inicial")
parser.add_argument("--politica", type=str, default="~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-19_12-28-32/exported/policy.pt")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--offsets", type=float, nargs="+", default=[-40.0, 0.0, 40.0], help="q6 inicial en grados")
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
UMBRAL_LIFT = 0.05


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[O] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    nombres = list(robot.data.joint_names)
    i1, i5, i6 = nombres.index("joint1"), nombres.index("joint5"), nombres.index("joint6")
    i_placa = nombres.index("placa_joint")
    pol = torch.jit.load(ruta, map_location=dev)
    pol.eval()
    ex = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
    ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, 3)
    ids = torch.arange(n, device=dev)

    print("\n[O] === q6 inicial distinto (la politica NO fue entrenada asi) ===")
    print(f"[O] 'levantado' = altura final > {100 * UMBRAL_LIFT:.0f} cm; angulos en grados; cierre = primer paso con placa_joint>0")
    print("[O] q6ini pedido | q6 medido t0 | vivos | levantados | paso cierre | q6 cierre | q1 cierre | q1+q6 | q1-q6 | yaw cierre | q6 final | yaw final | incl final | camino q6")
    with torch.inference_mode():
        for off in args_cli.offsets:
            obs, _ = env.reset()
            o = obs_pol(obs)
            jp = robot.data.joint_pos.torch.clone()
            jp[:, i6] = math.radians(off)
            robot.write_joint_position_to_sim_index(position=jp, env_ids=ids)
            # un paso con accion 0 para que la observacion refleje el nuevo estado
            a0 = torch.zeros_like(pol(o))
            obs, _, term, trunc, _ = env.step(a0)
            o = obs_pol(obs)
            z0 = tomate.data.root_pos_w.torch[:, 2].clone()
            vivo = ~(term | trunc)

            q = torch.zeros(n, T + 1, 3, device=dev)  # q1, q5, q6
            placa = torch.zeros(n, T + 1, device=dev)
            yaw = torch.zeros(n, T + 1, device=dev)
            incl = torch.zeros(n, T + 1, device=dev)
            lift = torch.zeros(n, T + 1, device=dev)
            valid = torch.zeros(n, T + 1, dtype=torch.bool, device=dev)

            def estado(t):
                jpp = robot.data.joint_pos.torch
                q[:, t, 0] = jpp[:, i1]
                q[:, t, 1] = jpp[:, i5]
                q[:, t, 2] = jpp[:, i6]
                placa[:, t] = jpp[:, i_placa]
                qe = ee.data.target_quat_w.torch[:, 0, :]
                vx = quat_apply(qe, ex)
                yaw[:, t] = torch.atan2(vx[:, 1], vx[:, 0])
                vz = quat_apply(qe, ez)
                incl[:, t] = torch.rad2deg(torch.acos(torch.clamp(-vz[:, 2], -1.0, 1.0)))
                lift[:, t] = tomate.data.root_pos_w.torch[:, 2] - z0

            estado(0)
            valid[:, 0] = vivo
            for t in range(T):
                a = pol(o)
                obs, rew, term, trunc, _ = env.step(a)
                o = obs_pol(obs)
                vivo &= ~(term | trunc)
                estado(t + 1)
                valid[:, t + 1] = vivo

            qd = q * G
            yd = yaw * G
            c = (placa > 0) & valid
            hay = c.any(1)
            ic = c.float().argmax(1)
            idx_fin = valid.long().cumsum(1).argmax(1)

            def en(x, idx):
                return x.gather(1, idx[:, None])[:, 0]

            def med(x, m):
                return float(x[m].mean()) if int(m.sum()) > 0 else float("nan")

            ok = valid[:, 1:] & valid[:, :-1]
            camino6 = ((qd[:, 1:, 2] - qd[:, :-1, 2]).abs() * ok).sum(1)
            lfin = en(lift, idx_fin)
            q1c, q6c, yc = en(qd[..., 0], ic), en(qd[..., 2], ic), en(yd, ic)
            print(
                f"[O] {off:+.0f} | {med(qd[:, 0, 2], valid[:, 0]):+.1f} | {int(valid[:, -1].sum())}/{n} | {int((lfin > UMBRAL_LIFT).sum())}/{n} | "
                f"{med(ic.float(), hay):.1f} | {med(q6c, hay):+.1f} | {med(q1c, hay):+.1f} | {med(q1c + q6c, hay):+.1f} | {med(q1c - q6c, hay):+.1f} | "
                f"{med(yc, hay):+.1f} | {med(en(qd[..., 2], idx_fin), valid[:, 0]):+.1f} | {med(en(yd, idx_fin), valid[:, 0]):+.1f} | "
                f"{med(en(incl, idx_fin), valid[:, 0]):.1f} | {med(camino6, valid[:, 0]):.1f}"
            )
    print("[O] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
