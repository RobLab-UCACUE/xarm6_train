"""1-dic: inclinacion ABSOLUTA de la pinza (grados desde la vertical) 10 pasos antes del cierre, al cierre y al final.
Solo lectura: sin Newton, sin entrenar. rollout/cargar_mlp copiados de diagnostico_altura_rangos.py (que ya corrio)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--umbral_cierre", type=float, default=0.5)
parser.add_argument("--modelos", nargs="+", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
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
from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo, _cierre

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


def rollout(env, u, mlp, T, semilla, eje, n):
    robot, tomate = u.scene["robot"], u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    reg = {k: torch.zeros(T, n, device=dev) for k in ("cierre", "lift", "tilt")}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["lift"][t] = tomate.data.root_pos_w.torch[:, 2] - z0
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
    out = dict(dy=dy, vivo=vivo, lift=reg["lift"].T, tilt=reg["tilt"].T, cierre=reg["cierre"].T)
    return {k: v.cpu() for k, v in out.items()}


def esc(x):
    qs = torch.quantile(x.float(), torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):.1f} ({float(qs[0]):.1f}..{float(qs[1]):.1f})"


def linea(zona, grupo, mk, i_ap, i_ci, i_fin):
    k = int(mk.sum())
    if k < 5:
        print(f"[I] {zona} | {grupo} | n={k}: muy pocos, no se calcula")
        return
    print(f"[I] {zona} | {grupo} | n={k} | incl 10 pasos antes del cierre {esc(i_ap[mk])} | incl al cierre {esc(i_ci[mk])} | "
          f"incl al final {esc(i_fin[mk])} | al cierre > 10 grados {float((i_ci[mk] > 10.0).float().mean()):.2f} | "
          f"al cierre > 15 grados {float((i_ci[mk] > 15.0).float().mean()):.2f}")


def resumen(nombre, rs):
    cat = lambda k: torch.cat([r[k] for r in rs], dim=0)
    tilt, cierre, lift, dy, vivo = cat("tilt"), cat("cierre"), cat("lift") * 100.0, cat("dy"), cat("vivo")
    n, T = tilt.shape
    assert T >= 100
    cerr = cierre > args_cli.umbral_cierre
    cerro = cerr.any(1) & vivo
    tc = cerr.int().argmax(1)
    ar = torch.arange(n)
    i_ci = tilt[ar, tc]
    i_ap = tilt[ar, (tc - 10).clamp(min=0)]
    i_fin = tilt[:, -1]
    lev = lift[:, -1] > UMBRAL * 100.0
    print(f"[I] === {nombre} | vivos {int(vivo.sum())}/{n} | sujetan alguna vez {int(cerro.sum())} | incl en grados desde la vertical ===")
    for zn, zm in (("todos", vivo), ("central", vivo & (dy >= -1.5) & (dy < 3.0))):
        linea(zn, "sujetan alguna vez", zm & cerro, i_ap, i_ci, i_fin)
        linea(zn, "levantados", zm & cerro & lev, i_ap, i_ci, i_fin)
        linea(zn, "cierran sin levantar", zm & cerro & ~lev, i_ap, i_ci, i_fin)


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[I] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[I] === fin ===")
    env.close()


main()
simulation_app.close()
