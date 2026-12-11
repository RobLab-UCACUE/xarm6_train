"""Politica determinista con el tomate en el anillo (XARM_ANILLO): que episodios terminan antes de tiempo, por que y en que posiciones."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--politica", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=128)
parser.add_argument("--pasos", type=int, default=240)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[T] politica: {ruta} | XARM_ANILLO = {os.environ.get('XARM_ANILLO')}")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    robot, tomate = u.scene["robot"], u.scene["object"]
    nombres = list(u.termination_manager.active_terms)
    pol = torch.jit.load(ruta, map_location=dev)
    pol.eval()
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        paso = torch.full((n,), -1, dtype=torch.long, device=dev)
        causa = torch.full((n,), -1, dtype=torch.long, device=dev)
        total_env = 0
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(pol(o))
            o = obs_pol(obs)
            fin = (term | trunc) & (paso < 0)
            total_env += int(fin.sum())
            if fin.any():
                c = torch.full((n,), -1, dtype=torch.long, device=dev)
                for k, nom in enumerate(nombres):
                    d = u.termination_manager.get_term(nom).bool()
                    c = torch.where((c < 0) & d, torch.full_like(c, k), c)
                paso = torch.where(fin, torch.full_like(paso, t), paso)
                causa = torch.where(fin, c, causa)
    muerto = paso >= 0
    x, y = p0[:, 0], p0[:, 1]
    r = torch.hypot(x, y)
    ang = torch.rad2deg(torch.atan2(y, x))
    print(f"[T] === {n} entornos, {T} pasos; terminan antes de tiempo {int(muerto.sum())}/{n} (contados en env.step: {total_env}) ===")
    print(f"[T] terminos activos: {nombres}")
    for k, nom in enumerate(nombres):
        m = causa == k
        if m.any():
            print(f"[T] causa {nom}: {int(m.sum())} | paso mediano {float(paso[m].float().median()):.0f}")
    m = muerto & (causa < 0)
    if m.any():
        print(f"[T] causa NO identificada (get_term sin True en ese paso): {int(m.sum())}")

    def tabla(titulo, v, cortes):
        print(f"[T] por {titulo}: n | terminan antes | causas")
        for lo, hi in cortes:
            mm = (v >= lo) & (v < hi)
            if int(mm.sum()) == 0:
                continue
            cs = ", ".join(f"{nom} {int((mm & (causa == k)).sum())}" for k, nom in enumerate(nombres) if int((mm & (causa == k)).sum()))
            print(f"[T]   [{lo:g},{hi:g}) | {int(mm.sum())} | {int((mm & muerto).sum())} | {cs}")

    tabla("angulo (grados; 0 = frente, + = hacia +y)", ang, [(-90, -60), (-60, -30), (-30, 0), (0, 30), (30, 60), (60, 90)])
    tabla("radio (m)", r, [(0.0, 0.45), (0.45, 0.55), (0.55, 0.66)])
    print("[T] primeros 12 que terminan (x, y, radio, angulo; paso; causa):")
    idx = torch.nonzero(muerto).flatten().tolist()
    for i in sorted(idx, key=lambda k: int(paso[k]))[:12]:
        cn = nombres[int(causa[i])] if int(causa[i]) >= 0 else "?"
        print(f"[T]   {float(x[i]):.2f}, {float(y[i]):+.2f}, {float(r[i]):.2f}, {float(ang[i]):+.0f}; {int(paso[i])}; {cn}")
    print("[T] === fin ===")
    env.close()


main()
simulation_app.close()
