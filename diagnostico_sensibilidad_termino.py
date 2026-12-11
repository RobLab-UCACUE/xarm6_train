"""3-dic (E): sensibilidad de la accion a un termino de observacion de 3 valores (x, y, z).
Solo lectura. Perturba la OBSERVACION (+/- delta cm del valor en metros, aplicando la escala del cfg, tambien por componente)
y mide cuanto cambia la accion. La trayectoria sigue con la politica sin perturbar (determinista, semilla 1000).
Uso: ... --politica <ruta> --termino object_position | objeto_menos_punta"""
import argparse, math, os, time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--politica", type=str, required=True)
parser.add_argument("--termino", type=str, default="object_position")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--delta_cm", type=float, default=3.0)
parser.add_argument("--pasos_medir", type=str, default="0,10,20,40")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"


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


def fila(v):
    return " ".join(f"{float(x):+7.3f}" for x in v)


def main():
    n = args_cli.num_envs
    medir = sorted(int(s) for s in args_cli.pasos_medir.split(","))
    T = max(medir)
    dcm = args_cli.delta_cm
    d = dcm / 100.0
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[S] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    term_cfg = getattr(cfg.observations.policy, args_cli.termino, None)
    if term_cfg is None:
        print(f"[S] ERROR: el cfg no tiene el termino {args_cli.termino}")
        simulation_app.close()
        return
    esc = term_cfg.scale
    if esc is None:
        escala = [1.0, 1.0, 1.0]
    elif isinstance(esc, (tuple, list)):
        escala = [float(x) for x in esc]
    else:
        escala = [float(esc)] * 3
    print(f"[S] termino {args_cli.termino}; escala por componente (x,y,z): {escala}")
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    sc = torch.tensor(escala, dtype=torch.float, device=dev)
    om = u.observation_manager
    nombres = om.active_terms["policy"]
    dims = om.group_obs_term_dim["policy"]
    off, c = {}, 0
    for nm, dm in zip(nombres, dims):
        t = math.prod(dm)
        off[nm] = (c, c + t)
        print(f"[S] termino {nm}: dims {dm} -> columnas {c}..{c + t - 1}")
        c += t
    pol = cargar_mlp(ruta, dev)
    if c != pol[0].in_features or args_cli.termino not in off or off[args_cli.termino][1] - off[args_cli.termino][0] != 3:
        print("[S] ERROR: la observacion no coincide con la MLP o el termino no tiene 3 valores; me detengo.")
        env.close()
        simulation_app.close()
        return
    ia = off[args_cli.termino][0]
    torch.manual_seed(1000)
    res = {}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        for k in range(T + 1):
            if k in medir:
                a0 = pol(o)
                pend = {}
                for e, nm in enumerate("xyz"):
                    op, omn = o.clone(), o.clone()
                    op[:, ia + e] += d * sc[e]
                    omn[:, ia + e] -= d * sc[e]
                    pend[nm] = (pol(op) - pol(omn)) / (2.0 * dcm)  # accion por cm del valor en metros
                desv_y = float((o[:, ia + 1] / sc[1]).std()) * 100.0  # cm
                res[k] = (a0, pend, desv_y)
            if k == T:
                break
            obs, rew, term, trunc, _ = env.step(pol(o))
            o = obs_pol(obs)
    for k in medir:
        a0, pend, desv_y = res[k]
        print(f"[S] === antes del paso {k + 1} (ya hechos {k}) ===")
        print(f"[S] columnas de accion:                    " + " ".join(f"{i:>7d}" for i in range(7)))
        print(f"[S] accion nominal, media entornos:   " + fila(a0.mean(0)))
        sd0 = a0.std(0)
        print(f"[S] accion nominal, desv entre ent.:  " + fila(sd0))
        for nm in "xyz":
            print(f"[S] d accion / d {nm} (por cm), media: " + fila(pend[nm].mean(0)))
        cambio = pend["y"].mean(0) * desv_y
        print(f"[S] desv real de y del termino = {desv_y:.2f} cm -> cambio de accion (col y) por ese rango: " + fila(cambio))
        print(f"[S] cambio por rango de y / desv entre entornos:          " + fila(cambio.abs() / sd0.clamp_min(1e-6)))
    print("[S] === fin ===")
    env.close()


main()
simulation_app.close()
