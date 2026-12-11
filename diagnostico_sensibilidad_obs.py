"""Sensibilidad de la accion de la politica a la posicion del tomate (observacion object_position).
Solo lectura: no entrena ni modifica el entorno. Perturba la OBSERVACION (+/- delta cm en x, y, z) y mide
cuanto cambia la accion. La trayectoria sigue con la politica sin perturbar (determinista, semilla 1000)."""
import argparse, math, os, time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--politica", type=str, required=True)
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
NOM = (0.5045, 0.0035)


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
    escala = cfg.observations.policy.object_position.scale
    escala = 1.0 if escala is None else float(escala)
    print(f"[S] escala de object_position en el cfg: {escala}")
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    robot, tomate = u.scene["robot"], u.scene["object"]
    om = u.observation_manager
    nombres = om.active_terms["policy"]
    dims = om.group_obs_term_dim["policy"]
    off, c = {}, 0
    for nm, dm in zip(nombres, dims):
        t = math.prod(dm)
        off[nm] = (c, c + t)
        print(f"[S] termino {nm}: dims {dm} -> columnas {c}..{c + t - 1}")
        c += t
    print(f"[S] total columnas de la observacion: {c}")
    if c != cargar_mlp(ruta, dev)[0].in_features or "object_position" not in off:
        print("[S] ERROR: la observacion no coincide con la MLP de 37 entradas o falta object_position; me detengo.")
        env.close()
        return
    ia = off["object_position"][0]
    pol = cargar_mlp(ruta, dev)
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
                    op[:, ia + e] += d * escala
                    omn[:, ia + e] -= d * escala
                    pend[nm] = (pol(op) - pol(omn)) / (2.0 * dcm)  # accion por cm
                p = tomate.data.root_pos_w.torch[:, :3] - robot.data.root_pos_w.torch[:, :3]
                dif = (o[:, ia:ia + 3] / escala - p).abs().max() * 100.0
                dy = (p[:, 1] - NOM[1]) * 100.0
                res[k] = (a0, pend, float(dif), dy)
            if k == T:
                break
            obs, rew, term, trunc, _ = env.step(pol(o))
            o = obs_pol(obs)
    for k in medir:
        a0, pend, dif, dy = res[k]
        print(f"[S] === antes del paso {k + 1} (ya hechos {k}) | comprobacion obs/escala vs mundo-raiz: diferencia max {dif:.2f} cm (esperado ~0 si la base no esta rotada) ===")
        print(f"[S] columnas de accion:              " + " ".join(f"{i:>7d}" for i in range(7)))
        print(f"[S] accion nominal, media entornos:  " + fila(a0.mean(0)))
        print(f"[S] accion nominal, desv entre ent.: " + fila(a0.std(0)))
        for nm in "xyz":
            print(f"[S] d accion / d {nm} (por cm), media: " + fila(pend[nm].mean(0)))
            print(f"[S] d accion / d {nm} (por cm), desv:  " + fila(pend[nm].std(0)))
        print(f"[S] desv de dy del tomate = {float(dy.std()):.2f} cm -> cambio de accion (col y) por ese rango: " + fila(pend['y'].mean(0) * float(dy.std())))
    print("[S] === fin ===")
    env.close()


main()
simulation_app.close()
