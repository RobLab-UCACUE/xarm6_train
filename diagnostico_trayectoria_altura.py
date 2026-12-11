"""2-dic: trayectoria de la altura del tomate y de la inclinacion de la pinza a partir del cierre (sin Newton, sin entrenar).
Grupos: 'levantados' (altura final > 5 cm), 'suben y bajan' (maximo > 5 cm pero final <= 5 cm) y 'no suben' (maximo <= 5 cm).
cargar_mlp/rollout copiados de diagnostico_pre_cierre.py (que ya corrio). Altura = z del tomate - z inicial (cm), como en [I]."""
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
OFFS = (0, 10, 20, 30, 40, 60, 80, 100, 150, 200)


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
    tomate = u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    reg = {k: torch.zeros(T, n, device=dev) for k in ("cierre", "tilt", "lift")}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
            reg["lift"][t] = (tomate.data.root_pos_w.torch[:, 2] - z0) * 100.0
    out = dict(vivo=vivo, tilt=reg["tilt"].T, lift=reg["lift"].T, cierre=reg["cierre"].T)
    return {k: v.cpu() for k, v in out.items()}


def esc(x):
    x = x.float()
    qs = torch.quantile(x, torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):.1f} ({float(qs[0]):.1f}..{float(qs[1]):.1f})"


def corr(a, b):
    a = a.float() - a.float().mean()
    b = b.float() - b.float().mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def resumen(mm, rs):
    cat = lambda k: torch.cat([r[k] for r in rs], dim=0)
    vivo, tilt, lift, cierre = cat("vivo"), cat("tilt"), cat("lift"), cat("cierre")
    N, T = tilt.shape
    cer = cierre > args_cli.umbral_cierre
    cerro = cer.any(1)
    t_c = cer.float().argmax(1)
    fin = lift[:, -1]
    mx = lift.max(1).values
    tm = lift.argmax(1)
    base = vivo & cerro
    grupos = {
        "levantados (final > 5 cm)": base & (fin > 5.0),
        "suben y bajan (max > 5, final <= 5)": base & (fin <= 5.0) & (mx > 5.0),
        "no suben (max <= 5)": base & (mx <= 5.0),
    }
    print(f"[T] === {mm} | episodios {N} | vivos {int(vivo.sum())} | cierran {int(base.sum())} ===")
    ga = lambda x, idx: x.gather(1, idx[:, None])[:, 0]
    tc_t = ga(tilt, t_c)
    tm_t = ga(tilt, tm)
    for nombre, mk in grupos.items():
        k = int(mk.sum())
        if k < 5:
            print(f"[T] {mm} | {nombre} | n={k}: muy pocos, no se calcula")
            continue
        print(f"[T] {mm} | {nombre} | n={k} | altura max {esc(mx[mk])} cm | paso del max menos paso del cierre {esc((tm - t_c)[mk])} | "
              f"altura final {esc(fin[mk])} cm | baja desde el max {esc((mx - fin)[mk])} cm")
        print(f"[T] {mm} | {nombre} | incl al cierre {esc(tc_t[mk])} | incl en el max {esc(tm_t[mk])} | incl al final {esc(tilt[:, -1][mk])}")
        if k >= 8:
            print(f"[T] {mm} | {nombre} | corr(baja desde el max, incl en el max - incl al cierre) {corr((mx - fin)[mk], (tm_t - tc_t)[mk]):+.2f}")
        for o in OFFS:
            idx = (t_c + o).clamp(max=T - 1)
            h = ga(lift, idx)[mk]
            print(f"[T] {mm} | {nombre} | cierre +{o:>3} pasos | altura {float(h.median()):.1f} cm | "
                  f"incl {float(ga(tilt, idx)[mk].median()):.1f} | altura > 4 cm: {float((h > 4.0).float().mean()):.2f}")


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
            print(f"[T] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[T] === fin ===")
    env.close()


main()
simulation_app.close()
