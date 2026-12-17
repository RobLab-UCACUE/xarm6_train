"""17-dic: comprobacion de la escalera (XARM_ESCALERA=1). No entrena ni usa la politica: acciones cero.

Por cada reinicio mide (salida [E]):
  - altura real de la cara superior de cada escalon (centro de la caja + alto/2) frente a la sorteada (env._h_escalon);
  - cuantos tomates caen en cada escalon (-1 = mesa);
  - al reiniciar: z del tomate frente a la esperada (reposo + 2 mm);
  - tras `--pasos` pasos con acciones cero: cuanto se movio la z del tomate respecto a su reposo (dz), y cuantos quedan hundidos/caidos (dz < -1 cm).

Uso (todas las variables van como prefijo, no export):
cd ~/IsaacLab && XARM_ALTURAS=1 XARM_ESCALERA=1 XARM_SIN_L3=1 XARM_ANILLO="0.376,0.65,-85,85" XARM_INVERSO_PROB=0 PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_escalera.py --headless --num_envs 64 --reinicios 3 --pasos 60 | grep -E "^\\[E\\]|Error|Traceback"
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Comprobacion de la escalera")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--reinicios", type=int, default=3)
parser.add_argument("--pasos", type=int, default=60)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

from xarm6_tasks import lift_pinza3_cfg as C

TAREA = "Xarm6-Pinza3-Tomate-v0"


def mm(v):
    return 1000.0 * float(v)


def main():
    if not C.ESCALERA:
        print("[E] ERROR: XARM_ESCALERA no esta en 1 (ni XARM_ALTURAS=1): nada que comprobar")
        return
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=args_cli.num_envs)
    env = gym.make(TAREA, cfg=cfg)
    env.reset()
    u = env.unwrapped
    dim = env.action_space.shape[-1]
    acc = torch.zeros(u.num_envs, dim, device=u.device)
    tomate = u.scene["object"]
    print(f"\n[E] === escalera: envs={u.num_envs} alto_caja={C.ESC_ALTO} h in [{C.ESC_H_MIN}, {C.ESC_H_MAX}] y_bordes={tuple(round(b, 3) for b in C.ESC_Y_BORDES)} ===")
    for rep in range(args_cli.reinicios):
        env.reset()
        h = u._h_escalon.clone()
        tops = torch.stack([u.scene[n].data.root_pos_w.torch[:, 2] + 0.5 * C.ESC_ALTO for n in C.ESC_NOMBRES], dim=1)
        err = (tops - h).abs()
        z0 = u._z0_tomate.clone()
        zt = tomate.data.root_pos_w.torch[:, 2]
        esc = u._escalon_tomate.clone()
        cuentas = {k: int((esc == k).sum()) for k in range(-1, len(C.ESC_NOMBRES))}
        dif = (h[:, 1:] - h[:, :-1]).abs()
        print(f"[E] reinicio {rep}: h sorteada min {mm(h.min()):.1f} mediana {mm(h.median()):.1f} max {mm(h.max()):.1f} mm | error cara superior max {mm(err.max()):.3f} mm | diferencia minima entre contiguos {mm(dif.min()):.1f} mm (mediana {mm(dif.median()):.1f})")
        print(f"[E] reinicio {rep}: tomates por escalon (-1 = mesa) {cuentas} | z tomate - (reposo + 2 mm): max |.| {mm((zt - z0 - 0.002).abs().max()):.3f} mm")
        for _ in range(args_cli.pasos):
            u_obs = env.step(acc)
        z1 = tomate.data.root_pos_w.torch[:, 2]
        z0b = u._z0_tomate
        dz = z1 - z0b
        hundidos = int((dz < -0.01).sum())
        subidos = int((dz > 0.01).sum())
        print(f"[E] reinicio {rep}: tras {args_cli.pasos} pasos, dz del tomate: mediana {mm(dz.median()):.2f} mm | min {mm(dz.min()):.2f} | max {mm(dz.max()):.2f} | hundidos/caidos (dz<-1 cm) {hundidos} | subidos (dz>+1 cm) {subidos}")
    print("[E] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
