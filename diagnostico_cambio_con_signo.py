"""1-dic: cambio CON SIGNO por articulacion desde el cierre hasta el final (levantados) y que pasa en los que
cierran sin levantar (distancia al tomate al cerrar, cierre final). Solo lectura: sin Newton, sin entrenar.
rollout/cargar_mlp copiados de diagnostico_movimiento_sin_proposito.py."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--umbral_cierre", type=float, default=0.5)
parser.add_argument("--umbral_tuerce", type=float, default=5.0, help="grados que sube la inclinacion desde el cierre")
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
    out = dict(dy=dy, vivo=vivo, lev=reg["lift"][-1] > UMBRAL,
               q=jq.permute(1, 0, 2), tilt=reg["tilt"].T, cierre=reg["cierre"].T, dist=reg["dist"].T)
    return {k: v.cpu() for k, v in out.items()}


def vec(v):
    return "/".join(f"{float(v[:, j].median()):+.1f}" for j in range(v.shape[1]))


def esc(x):
    qs = torch.quantile(x.float(), torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):.1f} ({float(qs[0]):.1f}..{float(qs[1]):.1f})"


def corr(a, b):
    if float(a.std()) < 1e-6 or float(b.std()) < 1e-6:
        return float("nan")
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def bloque_lev(zona, mk, dq, dt, ds):
    k = int(mk.sum())
    if k < 5:
        print(f"[S] {zona} | levantado | n={k}: muy pocos, no se calcula")
        return
    d, t, s = dq[mk], dt[mk], ds[mk]
    print(f"[S] {zona} | levantado | n={k} | cambio de incl desde el cierre {esc(t)} | cambio de j2+j3+j5 {esc(s)}")
    print(f"[S]   cambio CON SIGNO desde el cierre j1/j2/j3/j4/j5/j6 (grados, mediana) {vec(d)}")
    cs = " ".join(f"j{j + 1} {corr(t, d[:, j]):+.2f}" for j in range(6))
    print(f"[S]   correlacion (cambio de incl, cambio de cada articulacion): {cs} | con j2+j3+j5 {corr(t, s):+.2f}")
    for nom, sm in (("tuercen", t > args_cli.umbral_tuerce), ("no tuercen", t <= args_cli.umbral_tuerce)):
        kk = int(sm.sum())
        if kk < 5:
            print(f"[S]   {nom}: n={kk}: muy pocos")
            continue
        print(f"[S]   {nom} (incl sube > {args_cli.umbral_tuerce:g}): n={kk} | cambio de incl {esc(t[sm])} | "
              f"j1..j6 {vec(d[sm])} | j2+j3+j5 {esc(s[sm])}")


def bloque_cierra(zona, mk, tc, dist, cierre):
    k = int(mk.sum())
    if k < 5:
        print(f"[S] {zona} | cierra sin levantar | n={k}: muy pocos, no se calcula")
        return
    ar = torch.arange(len(tc))
    umb = args_cli.umbral_cierre
    cfin = cierre[:, -1][mk]
    frac = (cierre > umb).float().mean(1)[mk]
    print(f"[S] {zona} | cierra sin levantar | n={k} | paso de cierre {esc(tc[mk].float())} | "
          f"dist ee-tomate al cerrar (cm) {esc(dist[ar, tc][mk])} | dist final (cm) {esc(dist[:, -1][mk])} | "
          f"cierre final {esc(cfin)} | con cierre final > umbral {float((cfin > umb).float().mean()):.2f} | "
          f"fraccion de pasos cerrada {esc(frac)}")


def resumen(nombre, rs):
    cat = lambda k: torch.cat([r[k] for r in rs], dim=0)
    q, tilt, cierre, dist = cat("q"), cat("tilt"), cat("cierre"), cat("dist")
    dy, vivo, lev = cat("dy"), cat("vivo"), cat("lev")
    n, T, nj = q.shape
    assert nj == 6 and T >= 100
    cerr = cierre > args_cli.umbral_cierre
    cerro = cerr.any(1)
    tc = cerr.int().argmax(1)
    ar = torch.arange(n)
    dq = q[:, -1] - q[ar, tc]
    dt = tilt[:, -1] - tilt[ar, tc]
    ds = dq[:, 1] + dq[:, 2] + dq[:, 4]
    print(f"[S] === {nombre} | vivos {int(vivo.sum())}/{n} | levantados {int((vivo & lev).sum())} ===")
    print("[S] cambio con signo = final - paso de cierre (grados); incl = angulo de la pinza respecto a la vertical")
    zonas = (("todos", vivo), ("central", vivo & (dy >= -1.5) & (dy < 3.0)))
    for zn, zm in zonas:
        bloque_lev(zn, zm & lev & cerro, dq, dt, ds)
        bloque_cierra(zn, zm & ~lev & cerro, tc, dist, cierre)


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
            print(f"[S] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[S] === fin ===")
    env.close()


main()
simulation_app.close()
