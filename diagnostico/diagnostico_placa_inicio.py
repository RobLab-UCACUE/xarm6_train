"""17-dic: que hace la placa en los primeros pasos tras el reinicio (por que el 'paso de cierre' sale 0 en algunos episodios).
Solo lectura (sin Newton, sin entrenar). Basado en diagnostico_mesa_pestillo.py.

Datos verificados en el cfg: el reposo (init_state) solo fija joint2, joint3 y joint5, asi que placa_joint nace en su valor por defecto
(0.0 m, NO verificado en la simulacion); PLACA_ABRE = -0.025 m, PLACA_CIERRA = +0.020 m; cierre = (placa - ABRE)/(CIERRA - ABRE).
Con la placa en 0.0 m, cierre = 0.556 (>0.5).

Parte A (con la politica): primeros --pasos pasos. Imprime, para los primeros 6 entornos con cierre>0.5 en el paso 0 y para 4 sin eso:
  accion de la pinza, posicion de la placa (mm), cierre y la orden de placa interna (mm) si existe. Y cuantos entornos tienen cierre>0.5 en cada paso.
Parte B (acciones cero del brazo, pinza = +1 = abrir): lo mismo, solo el conteo y una fila de ejemplo.
Salida con etiqueta [P]. No se ha ejecutado al escribirlo (sin torch ni Isaac Lab en el entorno del asistente; solo se reviso la sintaxis)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=10)
parser.add_argument("--semilla", type=int, default=3000)
parser.add_argument("--modelo", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
import torch.nn as nn
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from xarm6_tasks.recompensas_pinza3 import _tensor, PLACA_ABRE, PLACA_CIERRA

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


def leer(u):
    robot = u.scene["robot"]
    ids, _ = robot.find_joints("placa_joint")
    placa = _tensor(robot.data.joint_pos)[:, ids[0]].clone()
    cierre = torch.clamp((placa - PLACA_ABRE) / (PLACA_CIERRA - PLACA_ABRE), 0.0, 1.0)
    cmd = None
    try:
        term = u.action_manager.get_term("gripper_action")
        cmd = term._placa_cmd.clone()
    except Exception:
        pass
    return placa, cierre, cmd


def correr(env, u, T, n, mlp, etiqueta):
    dev = u.device
    G = torch.zeros(T, n, device=dev)
    P = torch.zeros(T, n, device=dev)
    C = torch.zeros(T, n, device=dev)
    M = torch.full((T, n), float("nan"), device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0, c0, m0 = leer(u)
        print(f"[P] {etiqueta}: tras el reinicio (antes del paso 0): placa media {float(p0.mean()) * 1000:.2f} mm (min {float(p0.min()) * 1000:.2f}, max {float(p0.max()) * 1000:.2f}) | cierre>0.5 en {int((c0 > 0.5).sum())} de {n}")
        for t in range(T):
            if mlp is not None:
                a = mlp(o)
            else:
                a = torch.zeros(n, 7, device=dev)
                a[:, 6] = 1.0
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            p, c, m = leer(u)
            G[t], P[t], C[t] = a[:, 6], p, c
            if m is not None:
                M[t] = m
    return G, P, C, M


def informe(etiqueta, G, P, C, M, filas):
    T, n = C.shape
    print(f"[P] {etiqueta}: entornos con cierre>0.5 por paso (0..{T - 1}): " + " ".join(str(int((C[t] > 0.5).sum())) for t in range(T)))
    for tit, idx in filas:
        for i in idx:
            print(f"[P]   {etiqueta} {tit} env {i}: [accion pinza | placa mm | cierre | orden mm] por paso")
            print("[P]     " + " ; ".join(f"{float(G[t, i]):+.2f}|{float(P[t, i]) * 1000:+.1f}|{float(C[t, i]):.2f}|" + ("-" if torch.isnan(M[t, i]) else f"{float(M[t, i]) * 1000:+.1f}") for t in range(T)))


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    ruta = os.path.join(BASE, args_cli.modelo)
    if not os.path.exists(ruta):
        print(f"[P] {args_cli.modelo}: no existe")
        env.close()
        return
    mlp = cargar_mlp(ruta, dev)
    torch.manual_seed(args_cli.semilla)
    G, P, C, M = correr(env, u, T, n, mlp, "A politica")
    cerr = torch.nonzero(C[0] > 0.5).flatten().tolist()[:6]
    abi = torch.nonzero(C[0] <= 0.5).flatten().tolist()[:4]
    informe("A politica", G, P, C, M, (("cierre>0.5 en paso 0", cerr), ("cierre<=0.5 en paso 0", abi)))
    torch.manual_seed(args_cli.semilla)
    G, P, C, M = correr(env, u, T, n, None, "B abrir")
    informe("B abrir", G, P, C, M, (("ejemplo", [0]),))
    print("[P] === fin ===")
    env.close()


main()
simulation_app.close()
