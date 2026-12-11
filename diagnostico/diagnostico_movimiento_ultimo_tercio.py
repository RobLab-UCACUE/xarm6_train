"""27-nov: movimiento sin proposito. Mide, por articulacion, (1) deriva en la aproximacion (pasos 1-30),
(2) movimiento desde el cierre hasta el final, (3) postura y movimiento residual en el ultimo tercio.
Solo lectura: sin Newton, sin entrenar."""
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
    out = dict(dy=dy, vivo=vivo, lev=reg["lift"][-1] > UMBRAL,
               q=jq.permute(1, 0, 2), tilt=reg["tilt"].T, cierre=reg["cierre"].T, dist=reg["dist"].T)
    return {k: v.cpu() for k, v in out.items()}


def metricas(q, tilt, cierre, dist, umb):
    n, T, nj = q.shape
    assert nj == 6 and tilt.shape == (n, T) and cierre.shape == (n, T) and dist.shape == (n, T)
    assert T >= 100
    dq = (q[:, 1:] - q[:, :-1]).abs()
    cerr = cierre > umb
    cerro = cerr.any(1)
    tc = cerr.int().argmax(1)
    ar = torch.arange(n)
    m = (torch.arange(T - 1)[None, :] >= tc[:, None]).float()[:, :, None]
    F = 2 * T // 3
    M = dict(
        cerro=cerro, tc=tc.float(),
        rec30=dq[:, :29].sum(1), dj5=q[:, 19, 4] - q[:, 9, 4], incl20=tilt[:, 19],
        retro=dist[:, 29] - dist[:, :30].min(1).values,
        rec_c=(dq * m).sum(1), neto_c=(q[:, -1] - q[ar, tc]).abs(), dincl_c=tilt[:, -1] - tilt[ar, tc],
        incl_f=tilt[:, F:].mean(1), incl_sd=tilt[:, F:].std(1), j5_f=q[:, F:, 4].mean(1),
        q1_der=q[:, F:, 0].mean(1) - q[:, 29, 0], rec_f=dq[:, F:].sum(1), neto_f=q[:, -1] - q[:, F])
    return M


def vec(v):
    return "/".join(f"{float(v[:, j].median()):.1f}" for j in range(6))


def vec_sq(v):
    out = []
    for j in range(6):
        qs = torch.quantile(v[:, j].float(), torch.tensor([0.1, 0.9]))
        out.append(f"{float(v[:, j].median()):+.1f} ({float(qs[0]):+.1f}..{float(qs[1]):+.1f})")
    return " ".join(out)


def esc(x):
    qs = torch.quantile(x.float(), torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):.1f} ({float(qs[0]):.1f}..{float(qs[1]):.1f})"


def bloque(zona, grupo, M, mk, con_cierre):
    k = int(mk.sum())
    if k < 5:
        print(f"[M] {zona} | {grupo} | n={k}: muy pocos, no se calcula")
        return
    g = {a: b[mk] for a, b in M.items()}
    print(f"[M] {zona} | {grupo} | n={k}")
    print(f"[M]   aprox pasos 1-30: recorrido j1/j2/j3/j4/j5/j6 (grados, mediana) {vec(g['rec30'])} | "
          f"j5 pasos 10->20 {esc(g['dj5'])} | incl paso 20 {esc(g['incl20'])} | retroceso cm {esc(g['retro'])}")
    if con_cierre:
        print(f"[M]   desde el cierre (paso {float(g['tc'].median()):.0f} mediana): recorrido {vec(g['rec_c'])} | "
              f"neto {vec(g['neto_c'])} | cambio de incl {esc(g['dincl_c'])}")
    print(f"[M]   ultimo tercio: incl media {esc(g['incl_f'])} | sd incl {esc(g['incl_sd'])} | j5 medio {esc(g['j5_f'])} | "
          f"deriva q1 {esc(g['q1_der'])} | recorrido {vec(g['rec_f'])}")
    print(f"[M]   ultimo tercio, cambio NETO con signo (ultimo paso - primer paso del tercio) j1/j2/j3/j4/j5/j6 mediana (p10..p90): {vec_sq(g['neto_f'])}")


def resumen(nombre, rs):
    cat = lambda k, d=0: torch.cat([r[k] for r in rs], dim=d)
    q, tilt, cierre, dist = cat("q"), cat("tilt"), cat("cierre"), cat("dist")
    dy, vivo, lev = cat("dy"), cat("vivo"), cat("lev")
    M = metricas(q, tilt, cierre, dist, args_cli.umbral_cierre)
    print(f"[M] === {nombre} | vivos {int(vivo.sum())}/{len(vivo)} ===")
    print("[M] unidades: grados; recorrido = suma de |cambio por paso|, neto = |final - inicio| de la fase; "
          f"cierre > {args_cli.umbral_cierre}")
    print(f"[M] control: cierre max global {float(cierre.max()):.2f}; vivos que cierran {int((vivo & M['cerro']).sum())}; "
          f"levantados {int((vivo & lev).sum())}; levantados sin cierre {int((vivo & lev & ~M['cerro']).sum())}")
    zonas = (("todos", vivo), ("dy>3", vivo & (dy >= 3.0)),
             ("central", vivo & (dy >= -1.5) & (dy < 3.0)), ("dy<-1.5", vivo & (dy < -1.5)))
    for zn, zm in zonas:
        bloque(zn, "levantado", M, zm & lev, True)
        bloque(zn, "cerro sin levantar", M, zm & ~lev & M["cerro"], True)
        bloque(zn, "nunca cierra", M, zm & ~lev & ~M["cerro"], False)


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
            print(f"[M] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[M] === fin ===")
    env.close()


main()
simulation_app.close()
