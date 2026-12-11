"""27-nov: recompensa por termino (func x peso, por segundo) de fallos vs exitosos con dy>3, por ventana de pasos.
Sin Newton, sin entrenar."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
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

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
UMBRAL = 0.05
VENT = ((0, 10), (10, 20), (20, 30), (30, 60), (60, 120), (120, 240))
TOP = 12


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
    robot, tomate = u.scene["robot"], u.scene["object"]
    rm = u.reward_manager
    nt = len(rm.active_terms)
    torch.manual_seed(semilla)
    R = torch.zeros(T, n, nt, device=u.device)
    lift = torch.zeros(n, device=u.device)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        vivo = torch.ones(n, dtype=torch.bool, device=u.device)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            R[t] = rm._step_reward
            lift = tomate.data.root_pos_w.torch[:, 2] - z0
    return dict(dy=dy.cpu(), vivo=vivo.cpu(), lev=(lift > UMBRAL).cpu(), R=R.cpu())


def resumen(nombre, rs, nombres, pesos):
    R = torch.cat([r["R"] for r in rs], dim=1)
    dy = torch.cat([r["dy"] for r in rs])
    v = torch.cat([r["vivo"] for r in rs])
    lev = torch.cat([r["lev"] for r in rs])
    T = R.shape[0]
    mf = v & (dy >= 3.0) & ~lev
    me = v & (dy >= 3.0) & lev
    print(f"[R] === {nombre} | vivos {int(v.sum())}/{len(v)} | dy>3: fallos {int(mf.sum())}, exitosos {int(me.sum())} ===")
    print("[R] pesos en este entorno: " + ", ".join(f"{n_}={w:g}" for n_, w in zip(nombres, pesos)))
    print("[R] valores = media de (func x peso) por paso en la ventana; negativo = castigo")
    if int(mf.sum()) == 0 or int(me.sum()) == 0:
        print("[R] un grupo vacio, no se compara")
        return
    for a, b in VENT:
        b = min(b, T)
        if a >= b:
            continue
        f = R[a:b][:, mf].mean(dim=(0, 1))
        e = R[a:b][:, me].mean(dim=(0, 1))
        d = f - e
        orden = torch.argsort(-d.abs())[:TOP]
        print(f"[R] ventana pasos {a + 1}..{b}: SUMA fallos {float(f.sum()):+.3f} | exitosos {float(e.sum()):+.3f} | dif {float(d.sum()):+.3f}")
        print("[R]   termino | fallos | exitosos | dif (fallos-exitosos)")
        for i in orden.tolist():
            print(f"[R]   {nombres[i]} | {float(f[i]):+.4f} | {float(e[i]):+.4f} | {float(d[i]):+.4f}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    rm = u.reward_manager
    nombres = list(rm.active_terms)
    pesos = [float(c.weight) for c in rm._term_cfgs]
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[R] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, n) for r in range(args_cli.reps)]
        pesos = [float(c.weight) for c in rm._term_cfgs]
        resumen(mm, rs, nombres, pesos)
    print("[R] === fin ===")
    env.close()


main()
simulation_app.close()
