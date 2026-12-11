"""1-dic: torsion (cambio de inclinacion desde el cierre) por rango de altura final, y estado final
(distancia punta-tomate, cierre) de los que cierran sin levantar. Solo lectura: sin Newton, sin entrenar.
rollout/cargar_mlp copiados de diagnostico_altura_levantamiento.py (que ya corrio)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--umbral_cierre", type=float, default=0.5)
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
RANGOS = ((0.0, 8.0, "<8"), (8.0, 11.0, "8-11"), (11.0, 14.0, "11-14"), (14.0, 1e9, ">14"))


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
    reg = {k: torch.zeros(T, n, device=dev) for k in ("dist", "cierre", "lift", "tilt")}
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
            tp = tomate.data.root_pos_w.torch
            reg["dist"][t] = _dist_ee_tomate(u, cfg_o, cfg_e) * 100.0
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["lift"][t] = tp[:, 2] - z0
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
    out = dict(dy=dy, vivo=vivo, lev=reg["lift"][-1] > UMBRAL, lift=reg["lift"].T,
               tilt=reg["tilt"].T, cierre=reg["cierre"].T, dist=reg["dist"].T)
    return {k: v.cpu() for k, v in out.items()}


def esc(x):
    qs = torch.quantile(x.float(), torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):.1f} ({float(qs[0]):.1f}..{float(qs[1]):.1f})"


def bloque_rangos(mk, lf, dt):
    for lo, hi, nom in RANGOS:
        sel = mk & (lf >= lo) & (lf < hi)
        k = int(sel.sum())
        if k < 5:
            print(f"[R] levantado | altura final {nom} cm | n={k}: muy pocos, no se calcula")
            continue
        d = dt[sel]
        p90 = float(torch.quantile(d.float(), 0.9))
        print(f"[R] levantado | altura final {nom} cm | n={k} | cambio de incl mediana {float(d.median()):+.1f} "
              f"p90 {p90:+.1f} | fraccion que se tuerce (>5 grados) {float((d > 5.0).float().mean()):.2f}")


def bloque_cierra(mk, dist_f, cierre_f, lf):
    k = int(mk.sum())
    if k < 5:
        print(f"[R] cierra sin levantar | n={k}: muy pocos, no se calcula")
        return
    en_pinza = (dist_f[mk] < 4.0) & (cierre_f[mk] > args_cli.umbral_cierre)
    print(f"[R] cierra sin levantar | n={k} | altura final (cm) {esc(lf[mk])} | distancia punta-tomate final (cm) {esc(dist_f[mk])} | "
          f"cierre final {esc(cierre_f[mk])} | fraccion con tomate a <4 cm de la punta y pinza cerrada {float(en_pinza.float().mean()):.2f}")


def resumen(nombre, rs):
    cat = lambda k: torch.cat([r[k] for r in rs], dim=0)
    tilt, cierre, lift, dist = cat("tilt"), cat("cierre"), cat("lift") * 100.0, cat("dist")
    vivo, lev = cat("vivo"), cat("lev")
    n, T = tilt.shape
    assert T >= 100 and lift.shape == (n, T)
    cerr = cierre > args_cli.umbral_cierre
    cerro = cerr.any(1)
    tc = cerr.int().argmax(1)
    ar = torch.arange(n)
    dt = tilt[:, -1] - tilt[ar, tc]
    lf = lift[:, -1]
    print(f"[R] === {nombre} | vivos {int(vivo.sum())}/{n} | levantados {int((vivo & lev).sum())} ===")
    print("[R] altura final = z del tomate - z inicial (cm); cambio de incl desde el cierre (grados); zona: todos")
    bloque_rangos(vivo & lev & cerro, lf, dt)
    bloque_cierra(vivo & ~lev & cerro, dist[:, -1], cierre[:, -1], lf)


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
            print(f"[R] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[R] === fin ===")
    env.close()


main()
simulation_app.close()
