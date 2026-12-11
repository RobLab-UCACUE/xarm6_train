"""27-nov: serie temporal (pasos 10..240) de fallos y exitosos con dy > 3 (sin Newton, sin entrenar)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--modelos", nargs="+", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import gymnasium as gym
import torch
import torch.nn as nn
from isaaclab.managers import SceneEntityCfg
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo, _tensor, _cierre, _dist_ee_tomate

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
UMBRAL = 0.05
NOMS = ("dist", "ey", "ex", "ez", "incl", "a_pinza", "cierre", "j5", "q1", "alt")
PASOS = (10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 240)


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


def rollout(env, u, mlp, T, semilla, idx, eje, n):
    robot, tomate = u.scene["robot"], u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_o, cfg_e, cfg_r = SceneEntityCfg("object"), SceneEntityCfg("ee_frame"), SceneEntityCfg("robot")
    reg = {k: torch.zeros(T, n, device=dev) for k in ("ex", "ey", "ez", "dist", "cierre", "lift", "q1", "tilt", "ap")}
    jq = torch.zeros(T, n, 6, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            ee = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            tp = tomate.data.root_pos_w.torch
            reg["ex"][t] = (tp[:, 0] - ee[:, 0]) * 100.0
            reg["ey"][t] = (tp[:, 1] - ee[:, 1]) * 100.0
            reg["ez"][t] = (tp[:, 2] - ee[:, 2]) * 100.0
            reg["dist"][t] = _dist_ee_tomate(u, cfg_o, cfg_e)
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["lift"][t] = tp[:, 2] - z0
            reg["q1"][t] = torch.rad2deg(robot.data.joint_pos.torch[:, idx[0]])
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
            reg["ap"][t] = _tensor(u.action_manager.action)[:, 6]
            jq[t] = torch.rad2deg(robot.data.joint_pos.torch[:, idx])
    S = torch.stack([reg["dist"] * 100.0, reg["ey"], reg["ex"], reg["ez"], reg["tilt"], reg["ap"],
                     reg["cierre"], jq[:, :, 4], reg["q1"], reg["lift"] * 100.0], dim=2)
    res = dict(dy=dy, vivo=vivo, lev=reg["lift"][-1] > UMBRAL)
    out = {k: v.cpu() for k, v in res.items()}
    out["S"] = S.cpu()
    return out


def resumen(nombre, rs):
    S = torch.cat([r["S"] for r in rs], dim=1)
    dy = torch.cat([r["dy"] for r in rs])
    v = torch.cat([r["vivo"] for r in rs])
    lev = torch.cat([r["lev"] for r in rs])
    T = S.shape[0]
    pasos = [t for t in PASOS if t <= T]
    grupos = (("dy>3 NO levantados", v & (dy >= 3.0) & ~lev),
              ("dy>3 levantados", v & (dy >= 3.0) & lev),
              ("-1.5..3 levantados", v & (dy >= -1.5) & (dy < 3.0) & lev))
    print(f"[T] === {nombre} | vivos {int(v.sum())}/{len(v)} ===")
    print("[T] columnas por paso: " + " | ".join(NOMS) + "  (dist cm; ey, ex, ez cm tomate-pinza; incl, j5, q1 grados; alt cm)")
    for ng, mg in grupos:
        n_ = int(mg.sum())
        print(f"[T] {ng}: n {n_}")
        if n_ == 0:
            continue
        for t in pasos:
            vals = S[t - 1][mg].mean(0)
            txt = " | ".join(f"{float(x):+.2f}" for x in vals)
            print(f"[T]   paso {t}: {txt}")
    mf = v & (dy >= 3.0) & ~lev
    ids = torch.nonzero(mf).flatten()[:8]
    print("[T] fallos dy>3 individuales (dist cm | j5 grados) en los pasos " + str(pasos))
    for i in ids.tolist():
        txt = " ".join(f"{float(S[t - 1, i, 0]):.1f}" for t in pasos)
        txt2 = " ".join(f"{float(S[t - 1, i, 7]):.0f}" for t in pasos)
        print(f"[T]   dy {float(dy[i]):+.1f} | dist: {txt} | j5: {txt2}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    nombres = list(u.scene["robot"].joint_names)
    idx = [nombres.index("joint" + str(i)) for i in range(1, 7)]
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[T] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[T] === fin ===")
    env.close()


main()
simulation_app.close()
