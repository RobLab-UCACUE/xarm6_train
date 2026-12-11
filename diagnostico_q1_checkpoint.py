"""Politica determinista: la base (q1) sigue la posicion lateral del tomate? q1 final vs angulo del tomate."""
import argparse, os, time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--politica", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
UMBRAL = 0.05


def cargar_mlp(ruta, dev):
    import torch.nn as nn
    d = torch.load(ruta, map_location=dev, weights_only=False)
    sd = {k[4:]: v for k, v in d["actor_state_dict"].items() if k.startswith("mlp.")}
    mlp = nn.Sequential(nn.Linear(sd["0.weight"].shape[1], 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                        nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 7)).to(dev)
    mlp.load_state_dict(sd)
    mlp.eval()
    return mlp


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[Q] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    robot, tomate = u.scene["robot"], u.scene["object"]
    nombres = list(robot.joint_names)
    print(f"[Q] articulaciones: {nombres}")
    j1 = nombres.index("joint1")
    pol = cargar_mlp(ruta, dev)
    torch.manual_seed(1000)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        q0 = robot.data.joint_pos.torch[:, j1].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        ang = torch.rad2deg(torch.atan2(p0[:, 1], p0[:, 0]))
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        lfin = torch.zeros(n, device=dev)
        snaps = {}
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(pol(o))
            if (t + 1) in (20, 30, 60, 120):
                snaps[t + 1] = torch.rad2deg(robot.data.joint_pos.torch[:, j1].clone())
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            lfin = tomate.data.root_pos_w.torch[:, 2] - z0
        q1 = torch.rad2deg(robot.data.joint_pos.torch[:, j1].clone())
    q0d = torch.rad2deg(q0)
    ok = lfin > UMBRAL
    v = vivo
    print(f"[Q] === {n} entornos, {T} pasos; vivos {int(v.sum())}/{n}; estadisticas solo con vivos ===")
    print(f"[Q] q1 inicial medio {float(q0d[v].mean()):+.2f} deg | q1 final medio {float(q1[v].mean()):+.2f} deg, desv {float(q1[v].std()):.2f}, rango {float(q1[v].min()):+.1f}..{float(q1[v].max()):+.1f}")
    print(f"[Q] angulo del tomate desde la base: medio {float(ang[v].mean()):+.2f} deg, desv {float(ang[v].std()):.2f}, rango {float(ang[v].min()):+.1f}..{float(ang[v].max()):+.1f}")
    a_, q_ = ang[v], q1[v]
    am, qm = a_.mean(), q_.mean()
    var = ((a_ - am) ** 2).mean()
    b = ((a_ - am) * (q_ - qm)).mean() / var
    a0 = qm - b * am
    corr = torch.corrcoef(torch.stack([a_, q_]))[0, 1]
    print(f"[Q] ajuste q1_final = a + b*angulo_tomate: b = {float(b):+.2f} (1 = sigue, 0 = ignora), a = {float(a0):+.2f} deg, correlacion {float(corr):+.2f}")
    print("[Q] bin dy (cm) | n vivos | q1 final medio | angulo tomate medio | levantados (>5 cm)")
    for lo, hi in [(-4.5, -3.0), (-3.0, -1.5), (-1.5, 0.0), (0.0, 1.5), (1.5, 3.0), (3.0, 4.5), (4.5, 5.5)]:
        m = (dy >= lo) & (dy < hi) & v
        k = int(m.sum())
        if k == 0:
            print(f"[Q] [{lo:+.1f},{hi:+.1f}) | 0")
            continue
        print(f"[Q] [{lo:+.1f},{hi:+.1f}) | {k} | {float(q1[m].mean()):+.2f} | {float(ang[m].mean()):+.2f} | {int((m & ok).sum())}")
    print("[Q] q1 medio por bin y tiempo: paso 20 | 30 | 60 | 120 | final (240)")
    for lo, hi in [(-4.5, -3.0), (-3.0, -1.5), (-1.5, 0.0), (0.0, 1.5), (1.5, 3.0), (3.0, 4.5), (4.5, 5.5)]:
        m = (dy >= lo) & (dy < hi) & v
        if int(m.sum()) == 0:
            continue
        f = " | ".join(f"{float(snaps[k][m].mean()):+.1f}" for k in (20, 30, 60, 120))
        print(f"[Q] [{lo:+.1f},{hi:+.1f}) | n={int(m.sum())} | {f} | {float(q1[m].mean()):+.1f}")
    print("[Q] === fin ===")
    env.close()


main()
simulation_app.close()
