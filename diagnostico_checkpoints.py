"""Evalua varios checkpoints en una sola ejecucion (sin Newton): seguimiento de q1, inclinacion y joint5."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--verificar", type=str, default=None, help="<corrida>/<model_N.pt> cuya politica exportada debe coincidir")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--modelos", nargs="+", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
import torch.nn as nn
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo, accion_muneca_en_pinza, _tensor

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
UMBRAL = 0.05


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def cargar_mlp(ruta, dev):
    d = torch.load(ruta, map_location=dev, weights_only=False)
    sd = {k[4:]: v for k, v in d["actor_state_dict"].items() if k.startswith("mlp.")}
    mlp = nn.Sequential(nn.Linear(sd["0.weight"].shape[1], 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                        nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 7)).to(dev)
    mlp.load_state_dict(sd)
    mlp.eval()
    return mlp


def rollout(env, u, mlp, T, semilla, idx, eje, n):
    robot, tomate = u.scene["robot"], u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    res = {}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        ang = torch.rad2deg(torch.atan2(p0[:, 1], p0[:, 0]))
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        a5 = torch.zeros(T, n, device=dev)
        zh = torch.zeros(T, n, device=dev)
        aa = torch.zeros(T, n, 6, device=dev)
        g5 = torch.zeros(T, n, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            a5[t] = _tensor(u.action_manager.action)[:, 4]
            g5[t] = accion_muneca_en_pinza(u, cols=(4,))
            zh[t] = tomate.data.root_pos_w.torch[:, 2] - z0
            aa[t] = _tensor(u.action_manager.action)[:, :6]
            if t == 59 or t == T - 1:
                c = pinza_hacia_abajo(u, eje_local=eje, potencia=1.0)
                k = "A" if t == 59 else "B"
                res["incl" + k] = torch.rad2deg(torch.acos(c.clamp(0.0, 1.0))).cpu()
                res["j5" + k] = torch.rad2deg(robot.data.joint_pos.torch[:, idx[4]]).cpu()
        lfin = tomate.data.root_pos_w.torch[:, 2] - z0
        q1 = torch.rad2deg(robot.data.joint_pos.torch[:, idx[0]])
    res.update(dy=dy.cpu(), ang=ang.cpu(), vivo=vivo.cpu(), ok=(lfin > UMBRAL).cpu(), q1=q1.cpu())
    res.update(a5=a5.cpu(), g5=g5.cpu())
    res.update(zh=zh.cpu(), aa=aa.cpu())
    return res


def resumen(nombre, rs):
    cat = lambda k: torch.cat([r[k] for r in rs])
    dy, ang, v, ok, q1 = cat("dy"), cat("ang"), cat("vivo"), cat("ok"), cat("q1")
    iA, iB, jA, jB = cat("inclA"), cat("inclB"), cat("j5A"), cat("j5B")
    N, nv = len(v), int(v.sum())
    lev = v & ok
    nl = int(lev.sum())
    a_, q_ = ang[v], q1[v]
    am, qm = a_.mean(), q_.mean()
    b = ((a_ - am) * (q_ - qm)).mean() / ((a_ - am) ** 2).mean()
    corr = torch.corrcoef(torch.stack([a_, q_]))[0, 1]
    zonas = []
    for lo, hi in ((-9.0, -1.5), (-1.5, 3.0), (3.0, 9.0)):
        m = (dy >= lo) & (dy < hi) & v
        zonas.append(f"{int((m & ok).sum())}/{int(m.sum())}")
    if nl > 0:
        extra = f"incl60 {float(iA[lev].mean()):.1f} incl240 {float(iB[lev].mean()):.1f} | j5_60 {float(jA[lev].mean()):.1f} j5_240 {float(jB[lev].mean()):.1f}"
    else:
        extra = "sin levantados"
    print(f"[C] {nombre} | vivos {nv}/{N} | lev {nl} | b {float(b):+.2f} corr {float(corr):+.2f} | q1fin {float(q_.mean()):+.1f} | {extra} | lev/vivos dy<-1.5: {zonas[0]} ; -1.5..3: {zonas[1]} ; >3: {zonas[2]}")
    A5 = torch.cat([r["a5"] for r in rs], dim=1)
    G5 = torch.cat([r["g5"] for r in rs], dim=1)
    T5 = A5.shape[0]
    ZH = torch.cat([r["zh"] for r in rs], dim=1)
    AA = torch.cat([r["aa"] for r in rs], dim=1)
    if nl > 0:
        pts = [t for t in (20, 30, 40, 50, 60, 90, 120, T5) if t <= T5]
        txt = " ".join(f"{t}:{100 * float(ZH[t - 1][lev].mean()):.1f}" for t in pts)
        print(f"[Z] {nombre} altura del tomate (cm) por paso -> {txt}")
        for j in range(6):
            raw = float(AA[60:, :, j][:, lev].abs().sum(0).mean())
            net = float(AA[60:, :, j][:, lev].sum(0).mean())
            print(f"[V6] {nombre} joint{j + 1} pasos 61-fin: sum|a| {raw:.2f} | neta {net:+.2f}")
        for h in (0.05, 0.07, 0.09):
            gh = G5 * (ZH > h).float()
            t1 = float(gh[19:50][:, lev].sum(0).mean())
            t2 = float(gh[50:][:, lev].sum(0).mean())
            print(f"[H] {nombre} compuerta tomate>{100 * h:.0f} cm: sum|a5| pasos 20-50 {t1:.2f} | 51-fin {t2:.2f} | costo/episodio a peso -1: {0.02 * (t1 + t2):.3f}")
    if nl > 0:
        for nom5, (i0, i1) in (("20-50", (19, 50)), ("50-120", (50, 120)), ("120-fin", (120, T5))):
            i1 = min(i1, T5)
            if i1 <= i0:
                continue
            raw = float(A5[i0:i1][:, lev].abs().sum(0).mean())
            net = float(A5[i0:i1][:, lev].sum(0).mean())
            gat = float(G5[i0:i1][:, lev].sum(0).mean())
            print(f"[A5] {nombre} pasos {nom5}: sum|a5| {raw:.2f} | neta {net:+.2f} | con tomate sujeto {gat:.2f} | costo/episodio a peso -1 (dt 0.02): {0.02 * gat:.3f}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    robot = u.scene["robot"]
    nombres = list(robot.joint_names)
    idx = [nombres.index(f"joint{i}") for i in range(1, 7)]
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    if args_cli.verificar:
        pt = os.path.join(BASE, os.path.dirname(args_cli.verificar), "exported", "policy.pt")
        mlp = cargar_mlp(os.path.join(BASE, args_cli.verificar), dev)
        pol = torch.jit.load(pt, map_location=dev)
        pol.eval()
        with torch.inference_mode():
            obs, _ = env.reset()
            o = obs_pol(obs)
            dif = float((pol(o) - mlp(o)).abs().max())
        print(f"[C] verificacion {args_cli.verificar} vs {pt}: max|dif| = {dif:.2e}")
    print(f"[C] columnas: vivos | levantados | b, corr de q1 vs angulo | q1 final | inclinacion y joint5 (levantados) pasos 60 y {T} | levantados/vivos por zona de dy (cm); {args_cli.reps} repeticiones x {n} entornos")
    for m in args_cli.modelos:
        ruta = os.path.join(BASE, m)
        if not os.path.exists(ruta):
            print(f"[C] {m}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(m, rs)
    print("[C] === fin ===")
    env.close()


main()
simulation_app.close()
