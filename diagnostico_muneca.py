"""Diagnostico del giro de muneca: cuanto y cuando giran joint4/joint6 (y el yaw de la pinza) por fase."""
import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Giro de muneca por fase")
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
NOMBRES_FASE = ["aproximar", "agarre", "subida", "arriba"]


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def cum_alguna_vez(b):
    return torch.cummax(b.float(), dim=1).values > 0


def analizar(q, yaw, lift, placa, valid):
    n, t1, _ = q.shape
    cerro = cum_alguna_vez((placa > 0) & valid)
    subio = cum_alguna_vez((lift > 0.02) & valid)
    maxl = torch.where(valid, lift, torch.full_like(lift, -1e9)).max(1).values
    arriba = cum_alguna_vez((lift >= 0.9 * maxl[:, None]) & valid & (maxl[:, None] > 0.02))
    fase = torch.zeros(n, t1, dtype=torch.long, device=q.device)
    fase[cerro] = 1
    fase[subio] = 2
    fase[arriba] = 3

    dq = (q[:, 1:] - q[:, :-1]) * G  # n, T, 3 (joint4, joint5, joint6) en grados
    dy = yaw[:, 1:] - yaw[:, :-1]
    dy = torch.atan2(torch.sin(dy), torch.cos(dy)) * G
    ok = valid[:, 1:] & valid[:, :-1]
    fp = fase[:, 1:]

    print(f"\n[M] === giro de muneca (grados) | entornos vivos al final: {int(valid[:, -1].sum())}/{n} ===")
    print(f"[M] llegaron a: cierre {int(cerro[:, -1].sum())}, subida {int(subio[:, -1].sum())}, arriba {int(arriba[:, -1].sum())}")
    print("[M] fase | envs | pasos | camino q4 | camino q6 | neto q4 | neto q6 | camino yaw | neto yaw | |q5| medio")
    for f in range(5):
        m = ok if f == 4 else ok & (fp == f)
        nombre = "TOTAL" if f == 4 else NOMBRES_FASE[f]
        pasos = m.sum(1)
        e = pasos > 0
        if int(e.sum()) == 0:
            print(f"[M] {nombre}: sin datos")
            continue

        def med(x):
            return float(x[e].mean())

        p4 = (dq[..., 0].abs() * m).sum(1)
        p6 = (dq[..., 2].abs() * m).sum(1)
        n4 = (dq[..., 0] * m).sum(1)
        n6 = (dq[..., 2] * m).sum(1)
        py = (dy.abs() * m).sum(1)
        ny = (dy * m).sum(1)
        q5 = (q[:, 1:, 1].abs() * G * m).sum(1) / pasos.clamp(min=1)
        print(
            f"[M] {nombre} | {int(e.sum())} | {med(pasos.float()):.0f} | {med(p4):.1f} | {med(p6):.1f} | "
            f"{med(n4):+.1f} | {med(n6):+.1f} | {med(py):.1f} | {med(ny):+.1f} | {med(q5):.1f}"
        )
    m = ok
    ny = (dy * m).sum(1)
    e = m.sum(1) > 0
    print(f"[M] yaw neto total por entorno: min {float(ny[e].min()):+.1f}, media {float(ny[e].mean()):+.1f}, max {float(ny[e].max()):+.1f}")
    x = dq[..., 0][ok]
    y = dq[..., 2][ok]
    corr = ((x - x.mean()) * (y - y.mean())).mean() / (x.std(unbiased=False) * y.std(unbiased=False) + 1e-9)
    print(f"[M] correlacion de pasos dq4 vs dq6: {float(corr):+.2f} (cerca de -1: giran en sentidos opuestos; +1: juntos)")
    for j, nom in ((0, "joint4"), (2, "joint6")):
        qj = q[..., j] * G
        mn = float(torch.where(valid, qj, torch.full_like(qj, 1e9)).min())
        mx = float(torch.where(valid, qj, torch.full_like(qj, -1e9)).max())
        ini = float(qj[:, 0].mean())
        idx_fin = valid.long().cumsum(1).argmax(1)
        fin = float(qj.gather(1, idx_fin[:, None]).mean())
        print(f"[M] {nom}: inicio medio {ini:+.1f}, final medio {fin:+.1f}, rango visitado [{mn:+.1f}, {mx:+.1f}]")
    print("[M] fases (definicion de este script): aproximar = antes de placa_joint>0; agarre = cerrada y tomate <2 cm; "
          "subida = hasta 90 % de su altura maxima; arriba = el resto")
    print("[M] === fin ===")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[M] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    dev = u.device
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    nombres = list(robot.data.joint_names)
    idx = [nombres.index(j) for j in ("joint4", "joint5", "joint6")]
    i_placa = nombres.index("placa_joint")
    pol = torch.jit.load(ruta, map_location=dev)
    pol.eval()

    q = torch.zeros(n, T + 1, 3, device=dev)
    yaw = torch.zeros(n, T + 1, device=dev)
    lift = torch.zeros(n, T + 1, device=dev)
    placa = torch.zeros(n, T + 1, device=dev)
    valid = torch.zeros(n, T + 1, dtype=torch.bool, device=dev)
    ex = torch.tensor([1.0, 0.0, 0.0], device=dev).expand(n, 3)
    z0 = tomate.data.root_pos_w.torch[:, 2].clone()

    def estado(t):
        jp = robot.data.joint_pos.torch
        q[:, t] = jp[:, idx]
        placa[:, t] = jp[:, i_placa]
        vx = quat_apply(ee.data.target_quat_w.torch[:, 0, :], ex)
        yaw[:, t] = torch.atan2(vx[:, 1], vx[:, 0])
        lift[:, t] = tomate.data.root_pos_w.torch[:, 2] - z0

    with torch.inference_mode():
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        estado(0)
        valid[:, 0] = True
        o = obs_pol(obs)
        for t in range(T):
            a = pol(o)
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            estado(t + 1)
            valid[:, t + 1] = vivo
        analizar(q, yaw, lift, placa, valid)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
