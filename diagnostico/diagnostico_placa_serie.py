"""16-dic: CUANDO y COMO reabre la pinza (el temblor de la placa que vio el usuario en Newton). Solo lectura (sin Newton, sin entrenar).
Basado en diagnostico_titubeo.py: mismo rollout determinista (mlp del actor, 64 entornos x reps) y mismas semillas.

Evento "reapertura" = el paso en que cierre (func _cierre) pasa de >0.5 a <=0.5 (el mismo que penaliza reabrir_pinza).
Para cada reapertura (solo episodios vivos en toda la ventana) imprime distribucion de: distancia punta-tomate (cm), altura del
tomate sobre su reposo (cm), paso del episodio, y los valores de la accion de la pinza (col 6) justo antes y despues.
Tambien: fraccion de cambios de signo de la accion con ambos valores pequenos (|a|<0.2, o sea vibracion alrededor de 0),
y una serie paso a paso (t, dist, lift, accion, cierre) de --ver episodios con >=3 cruces de cierre.
Salida con etiqueta [S]. No se ha ejecutado al escribirlo (el entorno del asistente no tiene torch ni Isaac Lab)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=80)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--semilla_base", type=int, default=3000)
parser.add_argument("--modelo", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
parser.add_argument("--cerca", type=float, default=0.06)
parser.add_argument("--ver", type=int, default=2, help="episodios con >=3 cruces de los que se imprime la serie")
parser.add_argument("--t_ini", type=int, default=10)
parser.add_argument("--t_fin", type=int, default=70)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
import torch.nn as nn
from isaaclab.managers import SceneEntityCfg
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from xarm6_tasks.recompensas_pinza3 import _tensor, _cierre

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"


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


def rollout(env, u, mlp, T, semilla, n):
    tomate = u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    A = torch.zeros(T, n, 7, device=dev)
    dist = torch.zeros(T, n, device=dev)
    lift = torch.zeros(T, n, device=dev)
    cierre = torch.zeros(T, n, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        tm = torch.full((n,), -1, dtype=torch.long, device=dev)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            a = mlp(o)
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            A[t] = a
            tm = torch.where(vivo & (term | trunc), torch.full_like(tm, t), tm)
            vivo &= ~(term | trunc)
            tp = tomate.data.root_pos_w.torch
            ee = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            dist[t] = torch.linalg.norm(tp - ee, dim=1)
            lift[t] = tp[:, 2] - z0
            cierre[t] = _cierre(u, cfg_r)
    t_idx = torch.arange(T, device=dev)[:, None]
    valid = (tm[None, :] < 0) | (t_idx < tm[None, :])
    return dict(A=A[..., 6].cpu(), dist=dist.cpu(), lift=lift.cpu(), cierre=cierre.cpu(), valid=valid.cpu())


def pct(x):
    x = x[torch.isfinite(x)].float()
    if x.numel() == 0:
        return "sin datos"
    q = torch.quantile(x, torch.tensor([0.1, 0.5, 0.9]))
    return f"p10 {float(q[0]):.2f} | mediana {float(q[1]):.2f} | p90 {float(q[2]):.2f}"


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    ruta = os.path.join(BASE, args_cli.modelo)
    if not os.path.exists(ruta):
        print(f"[S] {args_cli.modelo}: no existe")
        env.close()
        return
    mlp = cargar_mlp(ruta, u.device)
    rs = [rollout(env, u, mlp, T, args_cli.semilla_base + r, n) for r in range(args_cli.reps)]
    g = torch.cat([r["A"] for r in rs], dim=1)          # (T, N)
    dist = torch.cat([r["dist"] for r in rs], dim=1)
    lift = torch.cat([r["lift"] for r in rs], dim=1)
    cie = torch.cat([r["cierre"] for r in rs], dim=1)
    valid = torch.cat([r["valid"] for r in rs], dim=1)
    ok = valid.all(0)
    N = g.shape[1]
    c = cie > 0.5
    vp = valid[1:] & valid[:-1] & ok[None, :]
    reab = (c[:-1] & ~c[1:]) & vp
    cierr = (~c[:-1] & c[1:]) & vp
    cruces = ((c[1:] != c[:-1]) & vp).sum(0)
    print(f"[S] === {args_cli.modelo} | episodios vivos en toda la ventana {int(ok.sum())} de {N} | ventana {T} pasos ===")
    print(f"[S] cierres (abierta->cerrada): {int(cierr.sum())} | reaperturas (cerrada->abierta): {int(reab.sum())} | episodios con >=1 reapertura: {int((reab.sum(0) >= 1).sum())}")
    tt, ee = reab.nonzero(as_tuple=True)
    t1 = tt + 1
    if tt.numel():
        d = dist[t1, ee] * 100
        l = lift[t1, ee] * 100
        print(f"[S] reapertura: distancia punta-tomate (cm): {pct(d)} | con distancia > {args_cli.cerca * 100:.0f} cm: {int((d > args_cli.cerca * 100).sum())} de {tt.numel()}")
        print(f"[S] reapertura: altura del tomate sobre su reposo (cm): {pct(l)} | con tomate ya subido (>2 cm): {int((l > 2).sum())}")
        print(f"[S] reapertura: paso del episodio: {pct(t1.float())}")
        print(f"[S] reapertura: accion de la pinza antes {pct(g[tt, ee])} | despues {pct(g[t1, ee])}")
    tc, ec = cierr.nonzero(as_tuple=True)
    if tc.numel():
        print(f"[S] cierre: distancia punta-tomate (cm): {pct(dist[tc + 1, ec] * 100)} | paso: {pct((tc + 1).float())}")
    flip = ((g[1:] * g[:-1]) < 0) & vp
    pequeno = flip & (g[1:].abs() < 0.2) & (g[:-1].abs() < 0.2)
    print(f"[S] cambios de signo de la accion de la pinza: {int(flip.sum())} | con ambos valores |a|<0.2 (vibracion alrededor de 0): {int(pequeno.sum())}")
    cerca = (dist < args_cli.cerca) & (lift < 0.02) & valid & ok[None, :]
    print(f"[S] pasos cerca del tomate con |accion pinza|<0.1: {int(((g.abs() < 0.1) & cerca).sum())} de {int(cerca.sum())} | accion pinza cerca del tomate: {pct(g[cerca])}")
    ver = [int(i) for i in (cruces >= 3).nonzero(as_tuple=True)[0][:args_cli.ver]]
    for i in ver:
        print(f"[S] --- serie episodio {i} (>=3 cruces): t | dist cm | lift cm | accion pinza | cierre ---")
        for t in range(args_cli.t_ini, min(args_cli.t_fin, T)):
            print(f"[S] {t:3d} | {float(dist[t, i]) * 100:6.1f} | {float(lift[t, i]) * 100:5.1f} | {float(g[t, i]):+.2f} | {float(cie[t, i]):.2f}")
    print("[S] === fin ===")
    env.close()


main()
simulation_app.close()
