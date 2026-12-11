"""Diagnostico por articulacion (politica determinista): que joints se mueven y cuanto se inclina la pinza."""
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
from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo

TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
UMBRAL = 0.05
BINS = [(-4.5, -3.0), (-3.0, -1.5), (-1.5, 0.0), (0.0, 1.5), (1.5, 3.0), (3.0, 4.5), (4.5, 5.5)]


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[J] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    robot, tomate = u.scene["robot"], u.scene["object"]
    nombres = list(robot.joint_names)
    idx = [nombres.index(f"joint{i}") for i in range(1, 7)]
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    print(f"[J] eje_local de la pinza: {eje}")
    pol = torch.jit.load(ruta, map_location=dev)
    pol.eval()
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        qs = torch.zeros(T, n, 6, device=dev)
        cs = torch.zeros(T, n, device=dev)
        lfin = torch.zeros(n, device=dev)
        zs = torch.zeros(T, n, device=dev)
        from xarm6_tasks.recompensas_pinza3 import _tensor as _t5, accion_muneca_en_pinza as _g5
        a5 = torch.zeros(T, n, device=dev)
        g5 = torch.zeros(T, n, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(pol(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            qs[t] = torch.rad2deg(robot.data.joint_pos.torch[:, idx])
            cs[t] = pinza_hacia_abajo(u, eje_local=eje, potencia=1.0)
            lfin = tomate.data.root_pos_w.torch[:, 2] - z0
            zs[t] = lfin
            a5[t] = _t5(u.action_manager.action)[:, 4]
            g5[t] = _g5(u, cols=(4,))
    tilt = torch.rad2deg(torch.acos(cs.clamp(0.0, 1.0)))  # (T, n) grados respecto a la vertical
    v = vivo
    ok = lfin > UMBRAL
    m5 = ok & v
    print(f"[A5] episodios levantados y vivos: {int(m5.sum())} de {n}")
    if int(m5.sum()) > 0:
        dt5 = float(u.step_dt)
        for nom5, (i0, i1) in (("20-50", (19, 50)), ("50-120", (50, 120)), ("120-240", (120, 240))):
            i1 = min(i1, T)
            if i1 <= i0:
                continue
            raw = float(a5[i0:i1][:, m5].abs().sum(0).mean())
            net = float(a5[i0:i1][:, m5].sum(0).mean())
            gat = float(g5[i0:i1][:, m5].sum(0).mean())
            print(f"[A5] pasos {nom5}: sum|a5| {raw:.2f} | sum a5 neta {net:+.2f} | sum|a5| con tomate sujeto {gat:.2f} | costo a peso -1: {dt5 * gat:.3f}")
    pt = [t for t in (20, 60, 120, 180, 240) if t <= T]
    print(f"[J] === {n} entornos, {T} pasos; vivos {int(v.sum())}/{n}; levantados {int((v & ok).sum())} ===")
    for nom, m in (("levantados", v & ok), ("no levantados", v & ~ok)):
        k = int(m.sum())
        if k == 0:
            print(f"[J] inclinacion {nom}: 0 episodios")
            continue
        f = " | ".join(f"{float(tilt[t - 1][m].mean()):.1f}" for t in pt)
        print(f"[J] inclinacion de la pinza (grados) {nom} n={k}, pasos {pt}: {f}")
    m = v & ok
    if int(m.sum()) > 0:
        print("[J] SOLO levantados, por joint: q medio (deg) pasos 60|120|180|240 | rango 120-240 | camino 1-120 | camino 120-240")
        for j in range(6):
            q = qs[:, m, j]
            f = " | ".join(f"{float(q[t - 1].mean()):+.1f}" for t in (60, 120, 180, 240) if t <= T)
            seg = q[119:T]
            rango = (seg.max(0).values - seg.min(0).values).mean()
            c1 = (q[1:120] - q[0:119]).abs().sum(0).mean()
            c2 = (seg[1:] - seg[:-1]).abs().sum(0).mean()
            print(f"[J] joint{j + 1} | {f} | rango {float(rango):.1f} | camino {float(c1):.1f} | camino {float(c2):.1f}")
    print("[J] inclinacion por bin dy (cm): n vivos | levantados | inclinacion paso 60 | 120 | final")
    for lo, hi in BINS:
        mb = (dy >= lo) & (dy < hi) & v
        k = int(mb.sum())
        if k == 0:
            continue
        print(f"[J] [{lo:+.1f},{hi:+.1f}) | {k} | {int((mb & ok).sum())} | {float(tilt[59][mb].mean()):.1f} | {float(tilt[119][mb].mean()):.1f} | {float(tilt[T - 1][mb].mean()):.1f}")
    m = v & ok
    if int(m.sum()) > 0:
        print("[J] TRAYECTORIA (solo levantados, media): paso | altura tomate (cm) | inclinacion (deg) | joint2 | joint3 | joint5")
        for t in [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 150, 180, 210, 240]:
            if t > T:
                continue
            print(f"[J] t={t} | {float(zs[t - 1][m].mean()) * 100:.1f} | {float(tilt[t - 1][m].mean()):.1f} | {float(qs[t - 1, m, 1].mean()):+.1f} | {float(qs[t - 1, m, 2].mean()):+.1f} | {float(qs[t - 1, m, 4].mean()):+.1f}")
    print("[J] === fin ===")
    env.close()


main()
simulation_app.close()
