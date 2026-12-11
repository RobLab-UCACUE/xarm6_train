"""8-dic [Q2]: signo y tamano del efecto de q1 (joint1) sobre la punta, SIN entrenar. Suma un offset a la columna 0 de la accion
(joint1) durante los primeros N pasos y compara con la corrida sin offset (mismos 64 episodios, misma semilla). Solo lectura."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=str, default="5,10,20", help="pasos de medicion, separados por coma")
parser.add_argument("--offsets", type=str, default="-1,1", help="offsets de accion para joint1, separados por coma")
parser.add_argument("--semilla", type=int, default=1000)
parser.add_argument("--modelos", nargs="+", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
import torch.nn as nn
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from xarm6_tasks.recompensas_pinza3 import _tensor

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
PASOS = [int(x) for x in args_cli.pasos.split(",")]
OFFSETS = [float(x) for x in args_cli.offsets.split(",")]
RAD2DEG = 57.29578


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


def rollout(env, u, mlp, off, jid):
    robot, ee, tomate = u.scene["robot"], u.scene["ee_frame"], u.scene["object"]
    torch.manual_seed(args_cli.semilla)
    out = {}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        by = _tensor(robot.data.root_pos_w)[:, 1]
        out["dy"] = ((_tensor(tomate.data.root_pos_w)[:, 1] - by - NOM[1]) * 100.0).cpu()
        out["q10"] = _tensor(robot.data.joint_pos)[:, jid].clone().cpu()
        for t in range(max(PASOS)):
            a = mlp(o).clone()
            a[:, 0] += off
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            if (t + 1) in PASOS:
                root = _tensor(robot.data.root_pos_w)
                tip = _tensor(ee.data.target_pos_w)[..., 0, :]
                out[t + 1] = (_tensor(robot.data.joint_pos)[:, jid].clone().cpu(),
                              ((tip[:, 1] - root[:, 1]) * 100.0).cpu(), ((tip[:, 0] - root[:, 0]) * 100.0).cpu())
    return out


def main():
    n = args_cli.num_envs
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    ids, nombres = u.scene["robot"].find_joints("joint1")
    jid = ids[0]
    try:
        print(f"[Q2] terminos de accion: {list(u.action_manager.active_terms)} | dims: {list(u.action_manager.action_term_dim)} | joint1 = indice {jid} ({nombres})")
    except Exception as e:
        print(f"[Q2] no pude leer los terminos de accion: {e} | joint1 = indice {jid} ({nombres})")
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[Q2] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        base = rollout(env, u, mlp, 0.0, jid)
        rs = {off: rollout(env, u, mlp, off, jid) for off in OFFSETS}
        dy = base["dy"]
        zonas = (("dy<-1.5", dy < -1.5), ("-1.5..3", (dy >= -1.5) & (dy < 3.0)), ("dy>3", dy >= 3.0))
        print(f"[Q2] === {mm} | {n} episodios, semilla {args_cli.semilla} | signo: cambio de la punta en y (cm) por cambio de q1 (grados) ===")
        for K in PASOS:
            q1b, yb, xb = base[K]
            print(f"[Q2] paso {K} | sin offset: q1 propio desde t=0 (grados): " +
                  " | ".join(f"{nz} {float(((q1b - base['q10']) * RAD2DEG)[mz].mean()):+.2f}" for nz, mz in zonas) +
                  f" | punta y media {float(yb.mean()):+.2f} cm, x media {float(xb.mean()):.1f} cm")
            for off in OFFSETS:
                q1, y, x = rs[off][K]
                dq = (q1 - q1b) * RAD2DEG
                dyp = y - yb
                razon = float(dyp.mean()) / float(dq.mean()) if abs(float(dq.mean())) > 1e-6 else float("nan")
                print(f"[Q2] paso {K} | offset {off:+.1f}: q1 {float(dq.mean()):+.2f} grados (sd {float(dq.std()):.2f}) | punta y {float(dyp.mean()):+.2f} cm (sd {float(dyp.std()):.2f}) | razon {razon:+.3f} cm/grado (esperado ~ +/-{float(xb.mean()) * 0.01745:.2f} si gira alrededor de la base)")
    print("[Q2] === fin ===")
    env.close()


main()
simulation_app.close()
