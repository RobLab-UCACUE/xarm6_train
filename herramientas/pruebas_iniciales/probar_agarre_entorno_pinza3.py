"""Trayectoria guionizada (reposo -> previo -> agarre -> cerrar -> subir) dentro del entorno Xarm6-Pinza3-Tomate-v0, tomate 0 fijo."""
import argparse
import json
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Agarre guionizado dentro del entorno xArm6 + pinza v2")
parser.add_argument("--cinematica", type=str, default="~/xarm6_lab/herramientas/assets_y_escena/cinematica_pinza3.json")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta al terminar")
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
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=1)
    cfg.episode_length_s = 20.0  # solo para esta prueba: la secuencia dura ~5,3 s
    cfg.events.reset_object_position.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
    escala = float(cfg.actions.arm_action.scale)
    env = gym.make(TAREA, cfg=cfg)
    env.reset()
    u = env.unwrapped
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    cin = json.load(open(os.path.expanduser(args_cli.cinematica)))
    tm = cin["tomates"][0]
    rep = cin["reposo"]["q"]
    q_def = robot.data.default_joint_pos.torch[0].cpu().clone()
    print("\n[W] === agarre guionizado dentro del entorno (tomate 0 fijo) ===")
    print(f"[W] escala brazo={escala} | reposo JSON vs defecto: dif_max={max(abs(float(q_def[1]) - rep[0]), abs(float(q_def[2]) - rep[1]), abs(float(q_def[4]) - rep[2])):.5f}")

    def q_obj(q1, q2, q3, q5):
        q = q_def[:6].clone()
        q[0], q[1], q[2], q[4] = float(q1), float(q2), float(q3), float(q5)
        return q

    q_rep = q_def[:6].clone()
    q_prev = q_obj(tm["q1"], *tm["previo"])
    q_ag = q_obj(tm["q1"], *tm["agarre"])
    fases = [
        ("reposo", q_rep, q_rep, 25, 1.0),
        ("previo", q_rep, q_prev, 60, 1.0),
        ("agarre", q_prev, q_ag, 50, 1.0),
        ("espera", q_ag, q_ag, 20, 1.0),
        ("cierra", q_ag, q_ag, 30, -1.0),
        ("sube", q_ag, q_prev, 50, -1.0),
        ("sostiene", q_prev, q_prev, 30, -1.0),
    ]

    def terminos():
        try:
            return {n: round(float(v[0] if hasattr(v, "__len__") else v), 3) for n, v in u.reward_manager.get_active_iterable_terms(0)}
        except Exception as e:  # la API puede no existir en esta version
            return f"no disponible ({type(e).__name__})"

    c0 = tomate.data.root_pos_w.torch[0].cpu().clone()
    z_max, suma_rew, pasos_alto, fin = 0.0, 0.0, 0, False
    acc = torch.zeros(1, 7, device=u.device)
    paso = 0
    for nombre, qa, qb, n, g in fases:
        for k in range(n):
            f = (k + 1) / n
            q = qa + f * (qb - qa)
            acc[0, :6] = ((q - q_def[:6]) / escala).to(u.device)
            acc[0, 6] = g
            obs, rew, terminated, truncated, info = env.step(acc)
            if args_cli.pausa > 0:
                time.sleep(args_cli.pausa)
            paso += 1
            c = tomate.data.root_pos_w.torch[0].cpu()
            e = ee.data.target_pos_w.torch[0, 0].cpu()
            qj = robot.data.joint_pos.torch[0].cpu()
            z_max = max(z_max, float(c[2]))
            suma_rew += float(rew[0])
            pasos_alto += int(float(c[2]) > 0.162)
            fin = fin or bool(terminated[0] | truncated[0])
            if (k + 1) % 10 == 0 or k + 1 == n:
                d = c - e
                dedos = [round(float(qj[jx[f"dedo{i}_joint"]]), 3) for i in (1, 2, 3)]
                print(
                    f"[W] {paso:3d} {nombre:<8} k={k + 1:2d}/{n:2d} | tomate=({float(c[0] - c0[0]):+.3f}, {float(c[1] - c0[1]):+.3f}, z={float(c[2]):.3f}) "
                    f"| tomate-ee=({float(d[0]):+.3f}, {float(d[1]):+.3f}, {float(d[2]):+.3f}) | placa={1000 * float(qj[jx['placa_joint']]):.1f} mm dedos={dedos} "
                    f"| rew={float(rew[0]):.4f} fin={bool(terminated[0] | truncated[0])}"
                )
                if nombre in ("espera", "cierra", "sube", "sostiene") and (k + 1) == n:
                    print(f"[W]      terminos (sin dt?): {terminos()}")
                    from isaaclab.utils.math import quat_apply
                    qq = ee.data.target_quat_w.torch[0, 0]
                    ejes = quat_apply(qq.expand(3, 4), torch.eye(3, device=qq.device))
                    print(f"[W]      quat_ee(xyzw)={[round(float(a), 3) for a in qq]} | ejes locales en mundo: "
                          f"x={[round(float(a), 2) for a in ejes[0]]} y={[round(float(a), 2) for a in ejes[1]]} z={[round(float(a), 2) for a in ejes[2]]}")
    print(f"[W] resumen: z_max={z_max:.3f} m (umbral levantado 0.162) | pasos con z>0.162: {pasos_alto} | suma_recompensa={suma_rew:.3f} | hubo_fin_de_episodio={fin}")
    print("[W] === fin ===")
    if args_cli.esperar:
        print("[W] ventana abierta (tomate sostenido). Ctrl+C en la terminal para salir.")
        acc[0, :6] = ((q_prev - q_def[:6]) / escala).to(u.device)
        acc[0, 6] = -1.0
        while simulation_app.is_running():
            env.step(acc)
            time.sleep(0.02)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
