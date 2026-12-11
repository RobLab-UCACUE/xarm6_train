"""27-nov: por que fallan los tomates con dy > 3 cm aunque q1 los siga (sin Newton, sin entrenar)."""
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
    reg = {k: torch.zeros(T, n, device=dev) for k in ("ex", "ey", "ez", "dist", "cierre", "lift", "q1", "tilt")}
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
    cerrado = reg["cierre"] > 0.5
    hay = cerrado.any(0)
    tc = torch.where(hay, cerrado.float().argmax(0), torch.full((n,), -1, device=dev))
    ii = tc.clamp(min=0)
    ar = torch.arange(n, device=dev)
    g = lambda k: reg[k][ii, ar]
    liftfin = reg["lift"][-1]
    res = dict(dy=dy, ang=ang, vivo=vivo, lev=liftfin > UMBRAL, hay=hay, tc=tc.float(),
               ey_c=g("ey"), ex_c=g("ex"), ez_c=g("ez"), dist_c=g("dist") * 100.0, tilt_c=g("tilt"), q1_c=g("q1"),
               mind=reg["dist"].min(0).values * 100.0, maxlift=reg["lift"].max(0).values * 100.0, liftfin=liftfin * 100.0)
    return {k: v.cpu() for k, v in res.items()}


def media(x, m):
    return float(x[m].mean()) if int(m.sum()) > 0 else float("nan")


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    zonas = (("dy<-1.5", d["dy"] < -1.5), ("-1.5..3", (d["dy"] >= -1.5) & (d["dy"] < 3.0)), ("dy>3", d["dy"] >= 3.0))
    print(f"[D] === {nombre} | vivos {int(v.sum())}/{len(v)} ===")
    print("[D] columnas: n | cerro | paso cierre | ey cm (tomate-pinza) |ey| | ex | ez | dist al cierre cm | inclin cierre | q1(cierre)-rumbo grados | dist minima cm | altura max / final cm")
    for nz, mz in zonas:
        for no, mo in (("levantados", d["lev"]), ("NO levantados", ~d["lev"])):
            m = v & mz & mo
            n_ = int(m.sum())
            if n_ == 0:
                print(f"[D] {nz} {no}: 0")
                continue
            h = m & d["hay"]
            nh = int(h.sum())
            print(f"[D] {nz} {no}: n {n_} | cerro {nh}/{n_} | paso {media(d['tc'], h):.0f} | ey {media(d['ey_c'], h):+.2f} |ey| {float(d['ey_c'][h].abs().mean()) if nh > 0 else float('nan'):.2f} | ex {media(d['ex_c'], h):+.2f} | ez {media(d['ez_c'], h):+.2f} | dist {media(d['dist_c'], h):.2f} | incl {media(d['tilt_c'], h):.1f} | q1-rumbo {media(d['q1_c'] - d['ang'], h):+.2f} | dmin {media(d['mind'], m):.2f} | alt {media(d['maxlift'], m):.1f}/{media(d['liftfin'], m):.1f}")
    mz = v & (d["dy"] >= 3.0) & ~d["lev"]
    ids = torch.nonzero(mz).flatten()[:14]
    print("[D] fallos con dy>3 (primeros 14): dy | rumbo | q1 al cierre | paso cierre (-1 = nunca) | ey | ex | ez | dist min | altura max | altura final")
    for i in ids.tolist():
        print(f"[D]   {float(d['dy'][i]):+.1f} | {float(d['ang'][i]):+.1f} | {float(d['q1_c'][i]):+.1f} | {int(d['tc'][i])} | {float(d['ey_c'][i]):+.2f} | {float(d['ex_c'][i]):+.2f} | {float(d['ez_c'][i]):+.2f} | {float(d['mind'][i]):.2f} | {float(d['maxlift'][i]):.1f} | {float(d['liftfin'][i]):.1f}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    nombres = list(u.scene["robot"].joint_names)
    idx = [nombres.index(f"joint{i}") for i in range(1, 7)]
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    for m in args_cli.modelos:
        ruta = os.path.join(BASE, m)
        if not os.path.exists(ruta):
            print(f"[D] {m}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(m, rs)
    print("[D] === fin ===")
    env.close()


main()
simulation_app.close()
