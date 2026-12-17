"""17-dic: por que no levantan los episodios VIVOS (sobre todo de mesa) con el pestillo. Solo lectura (sin Newton, sin entrenar).
Basado en diagnostico_titubeo.py: mismo rollout determinista (mlp del actor, 64 entornos x reps) y mismas semillas.

Ventana: --pasos pasos (por defecto 238, casi todo el episodio de 240). Un episodio es VIVO si no termina ni se trunca en la ventana.
Por episodio vivo se mide:
  - primer paso con accion de pinza <0 (con pestillo, desde ahi la placa queda cerrada; en la placa tarda ~20 pasos en cruzar 0.5 a 1.12 mm/paso)
  - paso en que la placa pasa de cierre>0.5 por primera vez (se ignoran los --ignorar primeros pasos: la placa nace en 0 mm = cierre 0.556) (cierre = _cierre(u, robot), el mismo del diagnostico de titubeo)
  - en ese paso: distancia horizontal punta-tomate (dxy), altura de la punta sobre el centro del tomate (dz, + = punta arriba)
    y cuanto se habia desplazado el tomate desde su posicion inicial
  - paso en que la punta llega a --cerca m del tomate (distancia 3D) y espera = cierre - llegada (negativo = cierra antes de llegar)
  - altura maxima y final del tomate sobre su reposo, y si la placa sigue cerrada al final
LEVANTADO = altura final del tomate sobre su reposo > --alto (0.08 m, igual que el umbral de altura del traspaso).
Categorias de los vivos NO levantados: nunca cierra | cierra lejos (dxy>--dxy_max o |dz|>--dz_max al cerrar) | cierra cerca y no levanta.
Zona: M = mesa (z0 <= 0.08), E = escalon (z0 > 0.08).
dy, ang, r0 se calculan respecto al ORIGEN DEL ENTORNO (supuesto: coincide con la base del robot; NO verificado).
Salida con etiqueta [M].
No se ha ejecutado al escribirlo (el entorno del asistente no tiene torch ni Isaac Lab; solo se reviso la sintaxis).
Ejecutar con XARM_CIERRE=pestillo XARM_PLACA_VEL=0.056 (la politica se entreno con pestillo)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=238)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--semilla_base", type=int, default=3000)
parser.add_argument("--modelos", nargs="+", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
parser.add_argument("--cerca", type=float, default=0.06)
parser.add_argument("--alto", type=float, default=0.08)
parser.add_argument("--dxy_max", type=float, default=0.03)
parser.add_argument("--dz_max", type=float, default=0.05)
parser.add_argument("--listar", type=int, default=30)
parser.add_argument("--ignorar", type=int, default=3, help="pasos iniciales que no cuentan para el cierre (transitorio: la placa nace en 0 mm = cierre 0.556)")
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
from xarm6_tasks.recompensas_pinza3 import _tensor, _cierre

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"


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


def rollout(env, u, mlp, T, semilla, n, orig):
    tomate = u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    dist = torch.zeros(T, n, device=dev)
    dxy = torch.zeros(T, n, device=dev)
    dz = torch.zeros(T, n, device=dev)
    lift = torch.zeros(T, n, device=dev)
    desp = torch.zeros(T, n, device=dev)
    cierre = torch.zeros(T, n, device=dev)
    acc6 = torch.zeros(T, n, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        tp0 = tomate.data.root_pos_w.torch.clone()
        z0 = tp0[:, 2].clone()
        banda = z0 > 0.08
        rel = tp0[:, :2] - orig[:, :2]
        r0 = torch.linalg.norm(rel, dim=1)
        ang = torch.rad2deg(torch.atan2(rel[:, 1], rel[:, 0]))
        dy = rel[:, 1]
        tm = torch.full((n,), -1, dtype=torch.long, device=dev)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            a = mlp(o)
            acc6[t] = a[:, 6]
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            tm = torch.where(vivo & (term | trunc), torch.full_like(tm, t), tm)
            vivo &= ~(term | trunc)
            tp = tomate.data.root_pos_w.torch
            ee = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            dist[t] = torch.linalg.norm(tp - ee, dim=1)
            dxy[t] = torch.linalg.norm(tp[:, :2] - ee[:, :2], dim=1)
            dz[t] = ee[:, 2] - tp[:, 2]
            lift[t] = tp[:, 2] - z0
            desp[t] = torch.linalg.norm(tp[:, :2] - tp0[:, :2], dim=1)
            cierre[t] = _cierre(u, cfg_r)
    t_idx = torch.arange(T, device=dev)[:, None]
    valid = (tm[None, :] < 0) | (t_idx < tm[None, :])
    return analizar(valid, dist, dxy, dz, lift, desp, cierre, banda, tm, r0, ang, dy, acc6)


def analizar(valid, dist, dxy, dz, lift, desp, cierre, banda, tm, r0, ang, dy, acc6):
    W, n = valid.shape
    dev = valid.device
    ar = torch.arange(n, device=dev)
    t_idx = torch.arange(W, device=dev)[:, None].expand(W, n)
    big = torch.full((W, n), W, device=dev)
    c = (cierre > 0.5) & (t_idx >= args_cli.ignorar)
    t_latch = torch.where((acc6 < 0) & valid, t_idx, big).min(0).values  # primer paso con accion de pinza <0 (con pestillo: desde ahi queda cerrada)
    t_close = torch.where(c & valid, t_idx, big).min(0).values
    t_near = torch.where((dist < args_cli.cerca) & valid, t_idx, big).min(0).values
    cerro = t_close < W
    llego = t_near < W
    ic = t_close.clamp(max=W - 1)
    lift_max = torch.where(valid, lift, torch.full_like(lift, -1.0)).max(0).values
    res = dict(ok=(tm < 0), banda=banda, cerro=cerro, llego=llego, t_close=t_close.float(),
               espera=(t_close - t_near).float(), dxy_c=dxy[ic, ar], dz_c=dz[ic, ar], desp_c=desp[ic, ar],
               lift_max=lift_max, t_latch=t_latch.float(), lift_fin=lift[W - 1], cierre_fin=cierre[W - 1], tm=tm.float(),
               r0=r0, ang=ang, dy=dy)
    return {k: v.cpu() for k, v in res.items()}


def pct(x):
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return "sin datos"
    q = torch.quantile(x.float(), torch.tensor([0.1, 0.5, 0.9]))
    return f"p10 {float(q[0]):.2f} | mediana {float(q[1]):.2f} | p90 {float(q[2]):.2f}"


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    N = len(d["ok"])
    ok = d["ok"]
    lev = ok & (d["lift_fin"] > args_cli.alto)
    print(f"[M] === {nombre} | {N} episodios | ventana {args_cli.pasos} pasos | levantado = altura final > {args_cli.alto} m ===")
    for zn, zm in (("E (escalon)", d["banda"]), ("M (mesa)", ~d["banda"])):
        z = zm
        term = z & ~ok
        viv = z & ok
        nolev = viv & ~lev
        nunca = nolev & ~d["cerro"]
        lejos = nolev & d["cerro"] & ((d["dxy_c"] > args_cli.dxy_max) | (d["dz_c"].abs() > args_cli.dz_max))
        cerca = nolev & d["cerro"] & ~lejos
        print(f"[M] {zn}: episodios {int(z.sum())} | terminados {int(term.sum())} | vivos {int(viv.sum())} | levantados {int((z & lev).sum())} | vivos NO levantados {int(nolev.sum())}")
        print(f"[M]   vivos NO levantados: nunca cierra {int(nunca.sum())} | cierra lejos {int(lejos.sum())} | cierra cerca y no levanta {int(cerca.sum())}")
        for tit, m in (("LEVANTADOS", z & lev), ("VIVOS NO LEVANTADOS", nolev)):
            cm = m & d["cerro"]
            print(f"[M]   {tit} ({int(m.sum())}; cierran {int(cm.sum())}):")
            print(f"[M]     paso de cierre {pct(d['t_close'][cm])}")
            tl = d["t_latch"][m]
            print(f"[M]     primer paso con accion de pinza <0 (el pestillo se engancha): {pct(tl[tl < args_cli.pasos])} | en los pasos 0-2: {int((tl <= 2).sum())} de {int(m.sum())} | nunca <0: {int((tl >= args_cli.pasos).sum())}")
            print(f"[M]     dxy al cerrar (cm) {pct(d['dxy_c'][cm] * 100)}")
            print(f"[M]     punta sobre el centro al cerrar (cm) {pct(d['dz_c'][cm] * 100)}")
            print(f"[M]     tomate desplazado antes de cerrar (cm) {pct(d['desp_c'][cm] * 100)}")
            print(f"[M]     espera llegada(<{args_cli.cerca} m)->cierre (pasos; <0 = cierra antes de llegar) {pct(d['espera'][cm & d['llego']])}")
            print(f"[M]     altura maxima del tomate (cm) {pct(d['lift_max'][m] * 100)} | placa cerrada al final: {int((d['cierre_fin'][m] > 0.5).sum())} de {int(m.sum())}")
    m = (~d["banda"]) & ok & ~lev
    idx = torch.nonzero(m).flatten()
    if idx.numel():
        idx = idx[torch.argsort(d["t_close"][idx])][: args_cli.listar]
    print(f"[M] MESA vivos NO levantados (se listan {int(idx.numel())}): dy(cm) | ang | r0(cm) | paso 1a accion<0 | paso cierre | dxy(cm) | dz(cm) | desp(cm) | h max(cm) | h final(cm) | espera")
    for i in idx.tolist():
        print(f"[M]   {d['dy'][i] * 100:+.1f} | {d['ang'][i]:+.0f} | {d['r0'][i] * 100:.1f} | {int(d['t_latch'][i])} | {int(d['t_close'][i]) if d['cerro'][i] else -1} | "
              f"{d['dxy_c'][i] * 100:.1f} | {d['dz_c'][i] * 100:+.1f} | {d['desp_c'][i] * 100:.1f} | {d['lift_max'][i] * 100:.1f} | {d['lift_fin'][i] * 100:.1f} | "
              f"{int(d['espera'][i]) if (d['cerro'][i] and d['llego'][i]) else 999}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    try:
        orig = u.scene.env_origins.to(dev)
    except Exception as e:
        print(f"[M] AVISO: no se pudo leer env_origins ({e}); dy/ang/r0 salen respecto al origen del mundo")
        orig = torch.zeros(n, 3, device=dev)
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[M] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, args_cli.semilla_base + r, n, orig) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[M] === fin ===")
    env.close()


main()
simulation_app.close()
