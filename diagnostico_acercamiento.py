"""27-nov: fallos (nunca cierra): geometria en el mayor acercamiento, inclinacion final y movimiento tardio (sin Newton, sin entrenar)."""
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
    eep = torch.zeros(T, n, 3, device=dev)
    jq = torch.zeros(T, n, 6, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        ang = torch.rad2deg(torch.atan2(p0[:, 1], p0[:, 0]))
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
            eep[t] = ee
            jq[t] = torch.rad2deg(robot.data.joint_pos.torch[:, idx])
    ar = torch.arange(n, device=dev)
    im = reg["dist"].argmin(0)
    gm = lambda k: reg[k][im, ar]
    liftfin = reg["lift"][-1]
    dee = torch.linalg.norm(eep[1:] - eep[:-1], dim=2) * 100.0
    djq = (jq[1:] - jq[:-1]).abs()
    t0 = min(120, T - 2)
    res = dict(dy=dy, ang=ang, vivo=vivo, lev=liftfin > UMBRAL, hay=(reg["cierre"] > 0.5).any(0), tm=im.float(),
               ey_m=gm("ey"), ex_m=gm("ex"), ez_m=gm("ez"), tilt_m=gm("tilt"), ap_m=gm("ap"),
               mind=reg["dist"].min(0).values * 100.0, cmax=reg["cierre"].max(0).values,
               tilt_f=reg["tilt"][-1], ee_tot=dee.sum(0), ee_tarde=dee[t0:].sum(0))
    for j in range(6):
        res["dj" + str(j + 1)] = djq[t0:, :, j].sum(0)
    return {k: v.cpu() for k, v in res.items()}


def media(x, m):
    return float(x[m].mean()) if int(m.sum()) > 0 else float("nan")


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    zonas = (("dy<-1.5", d["dy"] < -1.5), ("-1.5..3", (d["dy"] >= -1.5) & (d["dy"] < 3.0)), ("dy>3", d["dy"] >= 3.0))
    grupos = (("levantados", d["lev"]), ("NO levantados", ~d["lev"]))
    print(f"[D] === {nombre} | vivos {int(v.sum())}/{len(v)} ===")
    print("[D] MAYOR ACERCAMIENTO: n | cerro | paso | ey | ex | ez (cm, tomate-pinza) | dist min | incl | cierre max | a_pinza | incl final | camino pinza total / desde paso 120 (cm)")
    for nz, mz in zonas:
        for no, mo in grupos:
            m = v & mz & mo
            n_ = int(m.sum())
            if n_ == 0:
                print(f"[D] {nz} {no}: 0")
                continue
            print(f"[D] {nz} {no}: n {n_} | cerro {int((m & d['hay']).sum())} | paso {media(d['tm'], m):.0f} | ey {media(d['ey_m'], m):+.2f} | ex {media(d['ex_m'], m):+.2f} | ez {media(d['ez_m'], m):+.2f} | dmin {media(d['mind'], m):.2f} | incl {media(d['tilt_m'], m):.1f} | cierre max {media(d['cmax'], m):.2f} | a_pinza {media(d['ap_m'], m):+.2f} | incl fin {media(d['tilt_f'], m):.1f} | camino {media(d['ee_tot'], m):.1f}/{media(d['ee_tarde'], m):.1f}")
    print("[D] MOVIMIENTO TARDIO (desde el paso 120), grados recorridos: j1 | j2 | j3 | j4 | j5 | j6")
    for nz, mz in zonas:
        for no, mo in grupos:
            m = v & mz & mo
            n_ = int(m.sum())
            if n_ == 0:
                continue
            txt = " | ".join(f"{media(d['dj' + str(j)], m):.1f}" for j in range(1, 7))
            print(f"[D] {nz} {no}: n {n_} | {txt}")
    mf = v & (d["dy"] >= 3.0) & ~d["lev"]
    ids = torch.nonzero(mf).flatten()[:14]
    print("[D] fallos con dy>3 (primeros 14): dy | paso mayor acercamiento | ey | ex | ez | dist min | cierre max | a_pinza | incl final | camino pinza desde paso 120 (cm)")
    for i in ids.tolist():
        print(f"[D]   {float(d['dy'][i]):+.1f} | {int(d['tm'][i])} | {float(d['ey_m'][i]):+.2f} | {float(d['ex_m'][i]):+.2f} | {float(d['ez_m'][i]):+.2f} | {float(d['mind'][i]):.2f} | {float(d['cmax'][i]):.2f} | {float(d['ap_m'][i]):+.2f} | {float(d['tilt_f'][i]):.1f} | {float(d['ee_tarde'][i]):.1f}")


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
            print(f"[D] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[D] === fin ===")
    env.close()


main()
simulation_app.close()
