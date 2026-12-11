"""1-dic: altura final y maxima del tomate (cm) en los levantados y en los que cierran sin levantar, y si la altura
se relaciona con el cambio de inclinacion. Solo lectura: sin Newton, sin entrenar.
rollout/cargar_mlp copiados de diagnostico_cambio_con_signo.py (que ya corrio), con 'lift' devuelto por paso."""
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
            tp = tomate.data.root_pos_w.torch
            reg["dist"][t] = _dist_ee_tomate(u, cfg_o, cfg_e) * 100.0
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["lift"][t] = tp[:, 2] - z0
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
            jq[t] = torch.rad2deg(robot.data.joint_pos.torch[:, idx])
    out = dict(dy=dy, vivo=vivo, lev=reg["lift"][-1] > UMBRAL, lift=reg["lift"].T,
               q=jq.permute(1, 0, 2), tilt=reg["tilt"].T, cierre=reg["cierre"].T, dist=reg["dist"].T)
    return {k: v.cpu() for k, v in out.items()}


def esc(x):
    qs = torch.quantile(x.float(), torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):.1f} ({float(qs[0]):.1f}..{float(qs[1]):.1f})"


def corr(a, b):
    if float(a.std()) < 1e-6 or float(b.std()) < 1e-6:
        return float("nan")
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def bloque_lev(zona, mk, lf, lm, dt):
    k = int(mk.sum())
    if k < 5:
        print(f"[A] {zona} | levantado | n={k}: muy pocos, no se calcula")
        return
    f, m, t = lf[mk], lm[mk], dt[mk]
    mid = f.median()
    alto, bajo = f >= mid, f < mid
    mitad = ""
    if int(alto.sum()) >= 5 and int(bajo.sum()) >= 5:
        mitad = (f"cambio de incl: mitad que sube mas {float(t[alto].median()):+.1f} / "
                 f"mitad que sube menos {float(t[bajo].median()):+.1f}")
    print(f"[A] {zona} | levantado | n={k} | altura final (cm) {esc(f)} | altura maxima (cm) {esc(m)} | "
          f"corr(altura final, cambio de incl) {corr(f, t):+.2f} | {mitad}")


def bloque_cierra(zona, mk, lf, lm):
    k = int(mk.sum())
    if k < 5:
        print(f"[A] {zona} | cierra sin levantar | n={k}: muy pocos, no se calcula")
        return
    f, m = lf[mk], lm[mk]
    print(f"[A] {zona} | cierra sin levantar | n={k} | altura final (cm) {esc(f)} | altura maxima (cm) {esc(m)} | "
          f"con maximo > 5 cm en algun paso {float((m > 5.0).float().mean()):.2f}")


def resumen(nombre, rs):
    cat = lambda k: torch.cat([r[k] for r in rs], dim=0)
    q, tilt, cierre, lift = cat("q"), cat("tilt"), cat("cierre"), cat("lift") * 100.0
    dy, vivo, lev = cat("dy"), cat("vivo"), cat("lev")
    n, T, nj = q.shape
    assert nj == 6 and T >= 100 and lift.shape == (n, T)
    cerr = cierre > args_cli.umbral_cierre
    cerro = cerr.any(1)
    tc = cerr.int().argmax(1)
    ar = torch.arange(n)
    dt = tilt[:, -1] - tilt[ar, tc]
    lf, lm = lift[:, -1], lift.max(1).values
    print(f"[A] === {nombre} | vivos {int(vivo.sum())}/{n} | levantados {int((vivo & lev).sum())} ===")
    print("[A] altura = z del tomate - z inicial (cm); umbral de 'levantado' = 5 cm al final; cambio de incl desde el cierre")
    zonas = (("todos", vivo), ("central", vivo & (dy >= -1.5) & (dy < 3.0)))
    for zn, zm in zonas:
        bloque_lev(zn, zm & lev & cerro, lf, lm, dt)
        bloque_cierra(zn, zm & ~lev & cerro, lf, lm)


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
            print(f"[A] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[A] === fin ===")
    env.close()


main()
simulation_app.close()
