"""3-dic: correccion lateral. Por zona de dy y por grupo (cierra / nunca cierra) mide el error lateral ey
(tomate - punta, marco raiz, cm) y el cambio con signo de j1..j6 en la aproximacion. Solo lectura.
Asociacion, no causa: no calcula la contribucion de cada articulacion a la punta (sin cinematica)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--paso_fin", type=int, default=40, help="fin de la fase de aproximacion medida (indice de paso)")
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
from xarm6_tasks.recompensas_pinza3 import _cierre
from xarm6_tasks.observaciones_pinza3 import objeto_menos_punta

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)


def obs_pol(obs):
    return obs if torch.is_tensor(obs) else obs["policy"]


def _t(x):
    return x.torch if hasattr(x, "torch") else x


def cargar_mlp(ruta, dev):
    d = torch.load(ruta, map_location=dev, weights_only=False)
    sd = {k[4:]: v for k, v in d["actor_state_dict"].items() if k.startswith("mlp.")}
    mlp = nn.Sequential(nn.Linear(sd["0.weight"].shape[1], 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                        nn.Linear(128, 64), nn.ELU(), nn.Linear(64, 7)).to(dev)
    mlp.load_state_dict(sd)
    mlp.eval()
    return mlp


def rollout(env, u, mlp, T, semilla, idx, n):
    robot, tomate = u.scene["robot"], u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    jq = torch.zeros(T, n, 6, device=dev)
    ey = torch.zeros(T, n, device=dev)
    cierre = torch.zeros(T, n, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        dy = (p0[:, 1] - NOM[1]) * 100.0
        ang = torch.rad2deg(torch.atan2(p0[:, 1], p0[:, 0]))
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            e = _t(objeto_menos_punta(u)) * 100.0
            ey[t] = e[:, 1]
            cierre[t] = _cierre(u, cfg_r)
            jq[t] = torch.rad2deg(robot.data.joint_pos.torch[:, idx])
    out = dict(dy=dy, ang=ang, vivo=vivo, q=jq.permute(1, 0, 2), ey=ey.T, cierre=cierre.T)
    return {k: v.cpu() for k, v in out.items()}


def esc(x):
    qs = torch.quantile(x.float(), torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):+.1f} ({float(qs[0]):+.1f}..{float(qs[1]):+.1f})"


def vec(v):
    return "/".join(f"{float(v[:, j].median()):+.1f}" for j in range(v.shape[1]))


def corr(a, b):
    a = a.float() - a.float().mean()
    b = b.float() - b.float().mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def resumen(nombre, rs):
    cat = lambda k: torch.cat([r[k] for r in rs], dim=0)
    q, ey, cierre = cat("q"), cat("ey"), cat("cierre")
    dy, ang, vivo = cat("dy"), cat("ang"), cat("vivo")
    n, T, _ = q.shape
    F = args_cli.paso_fin
    assert T > F + 1 and F >= 20
    cerr = cierre > args_cli.umbral_cierre
    cerro = cerr.any(1)
    tc = cerr.int().argmax(1)
    ar = torch.arange(n)
    dq = q[:, F] - q[:, 0]                       # cambio con signo, grados
    rec = (q[:, 1:F + 1] - q[:, :F]).abs().sum(1)  # recorrido, grados
    dey = ey[:, F] - ey[:, 0]
    print(f"[L] === {nombre} | vivos {int(vivo.sum())}/{n} | cierran {int((vivo & cerro).sum())} ===")
    print(f"[L] ey = tomate - punta en y (cm, marco raiz). Cambios entre el paso 1 y el paso {F + 1}. "
          f"Columnas de j: j1/j2/j3/j4/j5/j6 (grados, con signo). 'ang' = rumbo del tomate desde la base (grados, convencion de signo sin verificar)")
    zonas = (("dy<-1.5", vivo & (dy < -1.5)), ("central", vivo & (dy >= -1.5) & (dy < 3.0)), ("dy>3", vivo & (dy >= 3.0)))
    for zn, zm in zonas:
        for gn, gm in (("cierra", zm & cerro), ("nunca cierra", zm & ~cerro)):
            k = int(gm.sum())
            if k < 5:
                print(f"[L] {zn} | {gn} | n={k}: muy pocos, no se calcula")
                continue
            print(f"[L] {zn} | {gn} | n={k} | dy {esc(dy[gm])} | ang {esc(ang[gm])}")
            print(f"[L]   ey paso1 {esc(ey[gm][:, 0])} | paso20 {esc(ey[gm][:, 19])} | paso{F + 1} {esc(ey[gm][:, F])} "
                  f"| cambio de ey {esc(dey[gm])}")
            print(f"[L]   cambio j1/j2/j3/j4/j5/j6 (med.) {vec(dq[gm])} | recorrido {vec(rec[gm])}")
            if gn == "cierra":
                print(f"[L]   al cerrar: paso {float(tc[gm].float().median()):.0f} (mediana) | ey {esc(ey[gm][torch.arange(k), tc[gm]])}")
    print(f"[L] correlacion (todos los vivos, n={int(vivo.sum())}) entre el cambio de ey y el cambio de cada j: "
          + " | ".join(f"j{j + 1} {corr(dey[vivo], dq[vivo][:, j]):+.2f}" for j in range(6)))
    mz = vivo & (dy < -1.5)
    print(f"[L] correlacion (solo dy<-1.5, n={int(mz.sum())}): "
          + " | ".join(f"j{j + 1} {corr(dey[mz], dq[mz][:, j]):+.2f}" for j in range(6)))
    print(f"[L] correlacion entre el cambio de j1 en la aproximacion y el rumbo del tomate (todos los vivos): "
          f"{corr(dq[vivo][:, 0], ang[vivo]):+.2f} (1 sigue, 0 ignora; signo sin verificar)")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    nombres = list(u.scene["robot"].joint_names)
    idx = [nombres.index("joint" + str(i)) for i in range(1, 7)]
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[L] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[L] === fin ===")
    env.close()


main()
simulation_app.close()
