"""3-dic (E): comprueba en el entorno real la observacion objeto_menos_punta: orden de terminos, columnas,
escala aplicada. Solo lectura; no necesita checkpoint (acciones cero)."""
import argparse, math
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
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


def main():
    n = args_cli.num_envs
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    esc = cfg.observations.policy.objeto_menos_punta.scale
    print(f"[V] escala de objeto_menos_punta en el cfg: {esc}")
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    om = u.observation_manager
    nombres = om.active_terms["policy"]
    dims = om.group_obs_term_dim["policy"]
    off, c = {}, 0
    for nm, dm in zip(nombres, dims):
        t = math.prod(dm)
        off[nm] = (c, c + t)
        print(f"[V] termino {nm}: dims {dm} -> columnas {c}..{c + t - 1}")
        c += t
    print(f"[V] total columnas: {c}")
    if "objeto_menos_punta" not in off or nombres[-1] != "objeto_menos_punta":
        print("[V] ERROR: objeto_menos_punta no esta o no es el ULTIMO termino; me detengo.")
        env.close()
        return
    i0, i1 = off["objeto_menos_punta"]
    with torch.inference_mode():
        obs, _ = env.reset()
        for _ in range(5):
            obs, rew, term, trunc, info = env.step(torch.zeros(n, 7, device=dev))
        o = obs if torch.is_tensor(obs) else obs["policy"]
        d = objeto_menos_punta(u, dz_obj=0.017)
        e = torch.tensor(esc, dtype=torch.float, device=dev) if isinstance(esc, (tuple, list)) else esc
        dif = float((o[:, i0:i1] - d * e).abs().max())
        print(f"[V] diferencia maxima entre la observacion y funcion*escala: {dif:.2e}")
        print("[V] observacion columnas %d-%d, media por componente: %s" % (i0, i1 - 1, [round(float(x), 3) for x in o[:, i0:i1].mean(0)]))
        print("[V] funcion en cm, media por componente: %s" % [round(float(x) * 100, 2) for x in d.mean(0)])
    print("[V] === fin ===")
    env.close()


main()
simulation_app.close()
