"""Comprueba si la liga L2 (empezar_en_previo) tiene efecto: posicion del brazo justo tras cada reinicio."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Efecto de L2 en los reinicios")
parser.add_argument("--num_envs", type=int, default=64)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"


def main():
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=args_cli.num_envs)
    print("\n[I] === diagnostico de inicio (L2) ===")
    print(f"[I] cfg: L2 prob={cfg.events.empezar_en_previo.params.get('prob')} | L4 prob={cfg.events.empezar_en_agarre.params.get('prob')}")
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    robot = u.scene["robot"]
    try:
        print(f"[I] eventos activos (en orden): {u.event_manager.active_terms}")
    except Exception as e:
        print(f"[I] active_terms no disponible ({type(e).__name__})")

    def informe(etiqueta, ids=None):
        q = robot.data.joint_pos.torch[:, :6]
        if ids is not None:
            q = q[ids]
        en_previo = q[:, 1] > 0.0  # previo: joint2 = +0,256 ; reposo: -0,506
        print(
            f"[I] {etiqueta}: en previo {int(en_previo.sum())}/{q.shape[0]} | joint2 min={float(q[:, 1].min()):+.3f} "
            f"max={float(q[:, 1].max()):+.3f} | primer entorno q={[round(float(x), 3) for x in q[0]]}"
        )

    env.reset()
    informe("justo tras env.reset()")
    acc = torch.zeros(u.num_envs, 7, device=u.device)
    with torch.inference_mode():
        _, _, term, trunc, _ = env.step(acc)
        informe("tras 1 paso con accion 0")
        for k in range(int(u.max_episode_length) + 5):
            _, _, term, trunc, _ = env.step(acc)
            fin = term | trunc
            if bool(fin.any()):
                ids = torch.nonzero(fin).flatten()
                informe(f"paso {k + 2}: justo tras el reinicio automatico ({len(ids)} entornos)", ids)
                break
    print("[I] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
