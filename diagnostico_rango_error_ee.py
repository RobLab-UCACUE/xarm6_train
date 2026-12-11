"""3-dic (E): rango del vector (punto de agarre del tomate - punta) en el marco raiz, por paso, con la politica dada.
Solo lectura: no entrena ni toca cfg/checkpoints. Sirve para elegir la escala de la observacion objeto_menos_punta.
Mide DESPUES de cada paso indicado (k=1 = tras un paso; no se verifico que ee_frame este actualizado justo tras el reset)."""
import argparse, math, os, time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--politica", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos_medir", type=str, default="1,10,20,40,120")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from xarm6_tasks.observaciones_pinza3 import objeto_menos_punta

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


def main():
    n = args_cli.num_envs
    medir = sorted(int(s) for s in args_cli.pasos_medir.split(","))
    T = max(medir)
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[R] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    pol = cargar_mlp(ruta, dev)
    torch.manual_seed(1000)
    res = {}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        for k in range(T + 1):
            if k in medir:
                res[k] = (objeto_menos_punta(u, dz_obj=0.017) * 100.0).clone()  # cm
            if k == T:
                break
            obs, rew, term, trunc, _ = env.step(pol(o))
            o = obs_pol(obs)
    for k in medir:
        d = res[k]
        print(f"[R] === tras {k} pasos: error (tomate-1,7cm) - punta, marco raiz, cm; {n} entornos ===")
        for e, nm in enumerate("xyz"):
            v = d[:, e]
            print(f"[R] {nm}: media {float(v.mean()):+7.2f} desv {float(v.std()):6.2f} min {float(v.min()):+7.2f} max {float(v.max()):+7.2f}")
        nor = torch.linalg.norm(d, dim=1)
        print(f"[R] norma: media {float(nor.mean()):6.2f} max {float(nor.max()):6.2f}")
    print("[R] === valor de la ENTRADA a la red (m * escala) por escala candidata: max |componente| en cada paso | desv de y ===")
    for esc in (10, 20, 40):
        lin = " | ".join(f"p{k}: {float(res[k].abs().max()) / 100.0 * esc:5.2f} / {float(res[k][:, 1].std()) / 100.0 * esc:4.2f}" for k in medir)
        print(f"[R] escala x{esc}: {lin}")
    print("[R] === fin ===")
    env.close()


main()
simulation_app.close()
