"""4-dic: ¿se mueve el tomate antes del cierre? Mide el desplazamiento xy del tomate (respecto a la base) desde el inicio hasta el primer paso con cierre > 0.5 (o hasta el final si nunca cierra). Solo lectura, sin Newton, sin entrenar."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--umbral_cm", type=float, default=1.0, help="desplazamiento (cm) que cuenta como movido")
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
from xarm6_tasks.recompensas_pinza3 import _cierre

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)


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
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    cierre = torch.zeros(T, n, device=dev)
    txy = torch.zeros(T, n, 2, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            txy[t] = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
            cierre[t] = _cierre(u, cfg_r)
    ar = torch.arange(n, device=dev)
    cerr = cierre > 0.5
    hay = cerr.any(0)
    tc = torch.where(hay, cerr.float().argmax(0), torch.full((n,), T - 1, dtype=torch.long, device=dev))
    disp = torch.linalg.norm(txy - p0[None], dim=2) * 100.0
    mt = torch.arange(T, device=dev)[:, None] <= tc[None, :]
    disp_pre = disp.masked_fill(~mt, 0.0).max(0).values
    dy = (p0[:, 1] - NOM[1]) * 100.0
    dy_c = (txy[tc, ar, 1] - NOM[1]) * 100.0
    hacia = dy.abs() - dy_c.abs()
    res = dict(vivo=vivo, hay=hay, tc=tc.float(), dy=dy, p0x=p0[:, 0] * 100.0, p0y=p0[:, 1] * 100.0,
               disp=disp_pre, hacia=hacia)
    return {k: v.cpu() for k, v in res.items()}


def med(x, m):
    return float(x[m].median()) if int(m.sum()) > 0 else float("nan")


def media(x, m):
    return float(x[m].mean()) if int(m.sum()) > 0 else float("nan")


def resumen(nombre, rs, umbral):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    print(f"[M] === {nombre} | vivos {int(v.sum())}/{len(v)} | umbral movido {umbral:.1f} cm ===")
    print(f"[M] NOM (m): x {NOM[0]}, y {NOM[1]} | tomate inicial respecto a la base (cm): x {float(d['p0x'][v].min()):.1f}..{float(d['p0x'][v].max()):.1f} | y {float(d['p0y'][v].min()):.1f}..{float(d['p0y'][v].max()):.1f}")
    zonas = (("dy<-1.5", d["dy"] < -1.5), ("-1.5..3", (d["dy"] >= -1.5) & (d["dy"] < 3.0)), ("dy>3", d["dy"] >= 3.0))
    grupos = (("cierra", d["hay"]), ("NO cierra", ~d["hay"]))
    print("[M] DESPLAZAMIENTO DEL TOMATE hasta el cierre (o hasta el final si nunca cierra): n | movidos > umbral | mediana cm | media cm | hacia el centro (cm, media; + = |dy| bajo)")
    for nz, mz in zonas:
        for ng, mg in grupos:
            m = v & mz & mg
            n_ = int(m.sum())
            if n_ == 0:
                print(f"[M] {nz} {ng}: 0")
                continue
            mov = int((m & (d["disp"] > umbral)).sum())
            print(f"[M] {nz} {ng}: n {n_} | movidos {mov} | mediana {med(d['disp'], m):.2f} | media {media(d['disp'], m):.2f} | hacia centro {media(d['hacia'], m):+.2f}")
    mf = v & (d["dy"] < -1.5) & d["hay"]
    ids = torch.nonzero(mf).flatten()[:12]
    print("[M] cierran con dy<-1.5 (primeros 12): dy | paso de cierre | desplazamiento cm | hacia centro cm")
    for i in ids.tolist():
        print(f"[M]   {float(d['dy'][i]):+.1f} | {int(d['tc'][i])} | {float(d['disp'][i]):.2f} | {float(d['hacia'][i]):+.2f}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[M] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, n) for r in range(args_cli.reps)]
        resumen(mm, rs, args_cli.umbral_cm)
    print("[M] === fin ===")
    env.close()


main()
simulation_app.close()
