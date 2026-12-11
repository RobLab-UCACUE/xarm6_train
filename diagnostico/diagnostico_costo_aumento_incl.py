"""1-dic: cuanto costaria el termino aumento_incl (peso y parametros del cfg) por checkpoint. Solo lectura.
rollout/cargar_mlp copiados de diagnostico_altura_rangos.py (que ya corrio); se agrega la llamada al termino."""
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
from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo, aumento_inclinacion_sujeto

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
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


def rollout(env, u, mlp, T, semilla, eje, n, p_term):
    tomate = u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    reg = {k: torch.zeros(T, n, device=dev) for k in ("f", "ref", "tilt", "lift")}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            reg["f"][t] = aumento_inclinacion_sujeto(u, **p_term)
            ref = getattr(u, "_incl_ref_cierre", None)
            reg["ref"][t] = ref if ref is not None else float("nan")
            reg["lift"][t] = tomate.data.root_pos_w.torch[:, 2] - z0
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
    out = dict(vivo=vivo, f=reg["f"].T, ref=reg["ref"].T, tilt=reg["tilt"].T, lift=reg["lift"].T)
    return {k: v.cpu() for k, v in out.items()}


def esc(x):
    qs = torch.quantile(x.float(), torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):.1f} ({float(qs[0]):.1f}..{float(qs[1]):.1f})"


def linea(nombre, mk, nsuj, media, aum, algo, topef):
    k = int(mk.sum())
    if k < 5:
        print(f"[K] {nombre} | n={k}: muy pocos, no se calcula")
        return
    print(f"[K] {nombre} | n={k} | pasos sujeto {esc(nsuj[mk])} | con algun costo {float(algo[mk].float().mean()):.2f} | "
          f"costo medio por paso sujeto (puntos) {esc(media[mk])} | aumento max sobre referencia (grados) {esc(aum[mk])} | "
          f"fraccion de pasos en el tope {float(topef[mk].mean()):.2f}")


def resumen(nombre, rs, peso, tope):
    cat = lambda k: torch.cat([r[k] for r in rs], dim=0)
    f, ref, tilt, lift, vivo = cat("f"), cat("ref"), cat("tilt"), cat("lift") * 100.0, cat("vivo")
    n, T = f.shape
    ar = torch.arange(n)
    suj = ~torch.isnan(ref)
    nsuj = suj.sum(1).float()
    alguna = suj.any(1) & vivo
    costo = f * abs(peso)
    media = (costo * suj).sum(1) / nsuj.clamp(min=1.0)
    algo = ((f > 0) & suj).any(1)
    topef = ((f >= tope - 1e-6) & suj).sum(1).float() / nsuj.clamp(min=1.0)
    aum = torch.where(suj, tilt - ref, torch.full_like(tilt, -1e9)).max(1).values
    primer = suj.int().argmax(1)
    dt = tilt[:, -1] - tilt[ar, primer]
    lev = lift[:, -1] > 5.0
    print(f"[K] === {nombre} | vivos {int(vivo.sum())}/{n} | sujetan alguna vez {int(alguna.sum())} ===")
    linea("sujetan alguna vez", alguna, nsuj, media, aum, algo, topef)
    linea("levantados (>5 cm)", alguna & lev, nsuj, media, aum, algo, topef)
    linea("se tuercen (incl final - incl al primer paso sujeto > 5 grados)", alguna & (dt > 5.0), nsuj, media, aum, algo, topef)
    linea("no se tuercen", alguna & (dt <= 5.0), nsuj, media, aum, algo, topef)


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    t_cfg = u.cfg.rewards.aumento_incl
    p_term = dict(t_cfg.params)
    peso, tope = float(t_cfg.weight), float(p_term.get("tope", 3.0))
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    print(f"[K] termino aumento_incl: peso {peso} | params {p_term}")
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[K] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, eje, n, p_term) for r in range(args_cli.reps)]
        resumen(mm, rs, peso, tope)
    print("[K] === fin ===")
    env.close()


main()
simulation_app.close()
