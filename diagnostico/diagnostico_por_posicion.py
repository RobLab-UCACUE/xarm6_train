"""Politica determinista con el tomate en posiciones aleatorias: que posiciones levanta y cuales no."""
import argparse, os, time
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--politica", type=str, required=True)
parser.add_argument("--num_envs", type=int, default=64)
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
NOM = (0.5045, 0.0035)  # TOMATE_POS del cfg
UMBRAL = 0.05           # m, criterio arbitrario de "levantado"


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[P] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    robot, tomate = u.scene["robot"], u.scene["object"]
    pol = torch.jit.load(ruta, map_location=dev)
    pol.eval()
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dx = (p0[:, 0] - NOM[0]) * 100.0
        dy = (p0[:, 1] - NOM[1]) * 100.0
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        lmax = torch.zeros(n, device=dev)
        lfin = torch.zeros(n, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(pol(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            l = tomate.data.root_pos_w.torch[:, 2] - z0
            lmax = torch.maximum(lmax, l)
            lfin = l
    ok = lfin > UMBRAL
    print(f"[P] === {n} entornos, {T} pasos; vivos al final {int(vivo.sum())}/{n}; 'levantado' = altura final > {100*UMBRAL:.0f} cm (arbitrario) ===")
    print(f"[P] levantados: {int(ok.sum())}/{n} | lift final medio {100*lfin.mean():.1f} cm | max medio {100*lmax.mean():.1f} cm")
    print("[P] desplazamiento del tomate respecto a la posicion antigua, en cm (dx: adelante +; dy: lateral +)")
    print("[P] bin dy (cm) | dx<0: n, levantados | dx>=0: n, levantados")
    for lo, hi in [(-8, -3.5), (-3.5, 0.5), (0.5, 5), (5, 10.5)]:
        fila = []
        for xl, xh in [(-3, 0), (0, 3)]:
            m = (dy >= lo) & (dy < hi) & (dx >= xl) & (dx < xh)
            fila.append(f"{int(m.sum())}, {int((m & ok).sum())}")
        print(f"[P] [{lo:+.1f},{hi:+.1f}) | {fila[0]} | {fila[1]}")
    print("[P] fallidos (dx, dy en cm; lift final cm):")
    idx = torch.nonzero(~ok).flatten().tolist()
    for i in sorted(idx, key=lambda k: float(dy[k]))[:40]:
        print(f"[P]   {float(dx[i]):+.1f}, {float(dy[i]):+.1f}; {100*float(lfin[i]):.1f}")
    print("[P] === fin ===")
    env.close()


main()
simulation_app.close()
