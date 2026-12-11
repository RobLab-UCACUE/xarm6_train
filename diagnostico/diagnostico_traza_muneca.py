"""Traza de joint6 y vecinas con la politica actual: vaiven o gesto coordinado."""
import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Traza de muneca")
parser.add_argument("--politica", type=str, default="~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate/2026-11-19_12-28-32/exported/policy.pt")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--cada", type=int, default=5, help="imprimir una fila cada N pasos")
parser.add_argument("--csv", type=str, default="~/xarm6_lab/logs/traza_muneca_env0.csv")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Pinza3-Tomate-v0"
G = 180.0 / math.pi
NOMBRES_FASE = ["aproximar", "agarre", "subida", "arriba"]
BANDA = 0.05  # grados por paso: por debajo se considera quieto


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def cum_alguna_vez(b):
    return torch.cummax(b.float(), dim=1).values > 0


def corr(x, y):
    return float(((x - x.mean()) * (y - y.mean())).mean() / (x.std(unbiased=False) * y.std(unbiased=False) + 1e-9))


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    ruta = os.path.expanduser(args_cli.politica)
    print(f"[T] politica: {ruta} (modificada {time.ctime(os.path.getmtime(ruta))})")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    obs, _ = env.reset()
    u = env.unwrapped
    dev = u.device
    robot, tomate = u.scene["robot"], u.scene["object"]
    nombres = list(robot.data.joint_names)
    jidx = [nombres.index(f"joint{i}") for i in range(1, 7)]
    i_placa = nombres.index("placa_joint")
    print(f"[T] paso de politica (step_dt): {getattr(u, 'step_dt', 'desconocido')} s")
    pol = torch.jit.load(ruta, map_location=dev)
    pol.eval()

    A = torch.zeros(n, T, 6, device=dev)
    q = torch.zeros(n, T + 1, 6, device=dev)
    placa = torch.zeros(n, T + 1, device=dev)
    lift = torch.zeros(n, T + 1, device=dev)
    valid = torch.zeros(n, T + 1, dtype=torch.bool, device=dev)
    z0 = tomate.data.root_pos_w.torch[:, 2].clone()

    def estado(t):
        jp = robot.data.joint_pos.torch
        q[:, t] = jp[:, jidx]
        placa[:, t] = jp[:, i_placa]
        lift[:, t] = tomate.data.root_pos_w.torch[:, 2] - z0

    with torch.inference_mode():
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        estado(0)
        valid[:, 0] = True
        o = obs_pol(obs)
        for t in range(T):
            a = pol(o)
            A[:, t] = a[:, :6]
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            estado(t + 1)
            valid[:, t + 1] = vivo

        # fases (misma definicion que diagnostico_muneca.py)
        cerro = cum_alguna_vez((placa > 0) & valid)
        subio = cum_alguna_vez((lift > 0.02) & valid)
        maxl = torch.where(valid, lift, torch.full_like(lift, -1e9)).max(1).values
        arriba = cum_alguna_vez((lift >= 0.9 * maxl[:, None]) & valid & (maxl[:, None] > 0.02))
        fase = torch.zeros(n, T + 1, dtype=torch.long, device=dev)
        fase[cerro] = 1
        fase[subio] = 2
        fase[arriba] = 3

        qd = q * G
        dq = qd[:, 1:] - qd[:, :-1]  # n,T,6 grados por paso
        ok = valid[:, 1:] & valid[:, :-1]
        sub = ok & (fase[:, 1:] == 2)

        print(f"\n[T] === traza (entorno 0; entornos vivos al final {int(valid[:, -1].sum())}/{n}) ===")
        print(f"[T] dispersion entre entornos de q6 (max sobre el tiempo): {float(qd[:, :, 5].std(0).max()):.2f} grados (si ~0: todos iguales)")
        print("[T] paso | fase | lift cm | a2 | a3 | a5 | a6 | q2 | q3 | q5 | q6   (a = accion cruda, q en grados)")
        for t in range(0, T, args_cli.cada):
            if not bool(valid[0, t]):
                break
            f = NOMBRES_FASE[int(fase[0, t])]
            print(
                f"[T] {t} | {f} | {100 * float(lift[0, t]):.1f} | {float(A[0, t, 1]):+.2f} | {float(A[0, t, 2]):+.2f} | "
                f"{float(A[0, t, 4]):+.2f} | {float(A[0, t, 5]):+.2f} | {float(qd[0, t, 1]):+.1f} | {float(qd[0, t, 2]):+.1f} | "
                f"{float(qd[0, t, 4]):+.1f} | {float(qd[0, t, 5]):+.1f}"
            )

        # puntos de giro de joint6 en la subida (entorno 0)
        m0 = sub[0]
        pasos_sub = torch.nonzero(m0).flatten().tolist()
        print(f"\n[T] subida del entorno 0: {len(pasos_sub)} pasos")
        giros = []
        ultimo = 0
        for t in pasos_sub:
            d = float(dq[0, t, 5])
            s = 1 if d > BANDA else (-1 if d < -BANDA else 0)
            if s != 0:
                if ultimo != 0 and s != ultimo:
                    giros.append((t, float(qd[0, t, 5])))
                ultimo = s
        print(f"[T] cambios de sentido de joint6 en la subida (banda {BANDA} grados/paso): {len(giros)}")
        print(f"[T] puntos de giro (paso, q6 en grados): {[(t, round(v, 1)) for t, v in giros]}")
        if len(pasos_sub) > 8:
            x = dq[0, pasos_sub, 5].clone()
            x = x - x.mean()
            esp = torch.fft.rfft(x).abs()
            k = int(esp[1:].argmax()) + 1
            print(f"[T] dq6 en la subida: periodo dominante {len(pasos_sub) / k:.1f} pasos (armonico {k}), "
                  f"amplitud de velocidad {float(x.abs().max()):.2f} grados/paso, |dq6| medio {float(dq[0, pasos_sub, 5].abs().mean()):.2f}")

        # magnitud de las acciones en la subida (todos los entornos)
        print("\n[T] |accion| media / maxima en la subida (joint1..6):")
        am = (A.abs() * sub[..., None]).sum((0, 1)) / sub.sum().clamp(min=1)
        aM = (A.abs() * sub[..., None]).amax((0, 1))
        print(f"[T] media: {[round(float(v), 2) for v in am]}")
        print(f"[T] maxima: {[round(float(v), 2) for v in aM]}")

        # correlaciones en la subida (todos los entornos)
        print("\n[T] correlacion en la subida de dq6 con dq_j (joints 1..5) y de a6 con a_j:")
        s6 = dq[..., 5][sub]
        a6 = A[..., 5][sub]
        print(f"[T] dq6 vs dq_j: {[round(corr(s6, dq[..., j][sub]), 2) for j in range(5)]}")
        print(f"[T] a6  vs a_j : {[round(corr(a6, A[..., j][sub]), 2) for j in range(5)]}")

        # CSV del entorno 0
        ruta_csv = os.path.expanduser(args_cli.csv)
        os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
        with open(ruta_csv, "w") as fh:
            fh.write("paso,fase,lift_cm," + ",".join(f"a{j}" for j in range(1, 7)) + "," + ",".join(f"q{j}" for j in range(1, 7)) + "\n")
            for t in range(T):
                if not bool(valid[0, t + 1]):
                    break
                fila = [t, int(fase[0, t]), 100 * float(lift[0, t])] + [float(A[0, t, j]) for j in range(6)] + [float(qd[0, t, j]) for j in range(6)]
                fh.write(",".join(f"{v:.4f}" if isinstance(v, float) else str(v) for v in fila) + "\n")
        print(f"[T] CSV completo del entorno 0: {ruta_csv}")
    print("[T] === fin ===")
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
