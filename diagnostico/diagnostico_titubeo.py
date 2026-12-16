"""16-dic: mide el TITUBEO (cerrar/no cerrar, temblor de muneca) de cada checkpoint. Solo lectura (sin Newton, sin entrenar).
Basado en diagnostico_traspaso.py: mismo rollout determinista (mlp del actor, 64 entornos x reps) y mismas semillas.

Ventana: los primeros --pasos pasos (por defecto 80: aproximacion + cierre + subida; el traspaso cae hacia el paso 51).
Solo se cuentan los episodios que siguen vivos en TODA la ventana.
Medidas por episodio:
  - cambios de signo de la accion de la pinza (columna 6 de la accion: <0 cierra, >=0 abre) CERCA del tomate
    (punta a menos de --cerca m del tomate y tomate aun abajo, lift<0.02 m) y en toda la ventana
  - cruces de cierre>0.5 (cierra, abre, vuelve a cerrar = 3 o mas)
  - pasos desde que la punta llega a --cerca m hasta que cierra (cierre>0.5 por primera vez)
  - muneca (columnas 3,4,5 = j4,j5,j6): |delta de accion| medio por paso e inversiones de sentido por paso
    (una inversion cuenta solo si los dos deltas pasan de --eps_osc)
Salida con etiqueta [Q] (detalle) y [QL] (una linea por modelo, para comparar checkpoints).
No se ha ejecutado al escribirlo (el entorno del asistente no tiene torch ni Isaac Lab)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=80)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--semilla_base", type=int, default=3000)
parser.add_argument("--modelos", nargs="+", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
parser.add_argument("--cerca", type=float, default=0.06)
parser.add_argument("--eps_osc", type=float, default=0.1)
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
COLS_MUNECA = (3, 4, 5)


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


def rollout(env, u, mlp, T, semilla, n):
    tomate = u.scene["object"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    A = torch.zeros(T, n, 7, device=dev)
    dist = torch.zeros(T, n, device=dev)
    lift = torch.zeros(T, n, device=dev)
    cierre = torch.zeros(T, n, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        banda = z0 > 0.08
        tm = torch.full((n,), -1, dtype=torch.long, device=dev)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            a = mlp(o)
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            A[t] = a
            tm = torch.where(vivo & (term | trunc), torch.full_like(tm, t), tm)
            vivo &= ~(term | trunc)
            tp = tomate.data.root_pos_w.torch
            ee = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            dist[t] = torch.linalg.norm(tp - ee, dim=1)
            lift[t] = tp[:, 2] - z0
            cierre[t] = _cierre(u, cfg_r)
    t_idx = torch.arange(T, device=dev)[:, None]
    valid = (tm[None, :] < 0) | (t_idx < tm[None, :])  # (T, n): el paso t es de este episodio (no de uno reiniciado)
    return analizar(A, valid, dist, lift, cierre, banda)


def analizar(A, valid, dist, lift, cierre, banda):
    W, n = valid.shape
    dev = valid.device
    ok = valid.all(0)
    g = A[..., 6]
    vp = valid[1:] & valid[:-1]
    cerca = (dist < args_cli.cerca) & (lift < 0.02) & valid
    flip_g = (g[1:] * g[:-1]) < 0
    f_cerca = (flip_g & cerca[1:] & cerca[:-1]).sum(0).float()
    f_tot = (flip_g & vp).sum(0).float()
    c = cierre > 0.5
    cruces = ((c[1:] != c[:-1]) & vp).sum(0).float()
    t_idx = torch.arange(W, device=dev)[:, None].expand(W, n)
    big = torch.full((W, n), W, device=dev)
    t_near = torch.where((dist < args_cli.cerca) & valid, t_idx, big).min(0).values
    t_close = torch.where(c & valid, t_idx, big).min(0).values
    llego, cerro = t_near < W, t_close < W
    espera = (t_close - t_near).float()
    cols = list(COLS_MUNECA)
    dA = A[1:, :, cols] - A[:-1, :, cols]  # (W-1, n, 3)
    npar = vp.sum(0).clamp(min=1).float()
    mdA = (dA.abs() * vp.unsqueeze(-1)).sum(0) / npar.unsqueeze(-1)  # (n, 3)
    vt = vp[1:] & vp[:-1]
    e = args_cli.eps_osc
    inv = ((dA[1:] * dA[:-1]) < 0) & (dA[1:].abs() > e) & (dA[:-1].abs() > e) & vt.unsqueeze(-1)
    osc = inv.sum(0).float() / vt.sum(0).clamp(min=1).float().unsqueeze(-1)  # (n, 3)
    res = dict(ok=ok, banda=banda, f_cerca=f_cerca, f_tot=f_tot, cruces=cruces, llego=llego, cerro=cerro, espera=espera,
               mdA=mdA, osc=osc)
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
    k = int(ok.sum())
    print(f"[Q] === {nombre} | episodios vivos en toda la ventana {k} de {N} | ventana {args_cli.pasos} pasos | cerca = punta a <{args_cli.cerca} m ===")
    if k == 0:
        print("[Q] ningun episodio vivo en toda la ventana")
        return
    fc, ft, cr = d["f_cerca"][ok], d["f_tot"][ok], d["cruces"][ok]
    print(f"[Q] cambios de signo de la accion de la pinza CERCA del tomate (por episodio): media {float(fc.mean()):.2f} | con >=1: {int((fc >= 1).sum())} | con >=3: {int((fc >= 3).sum())}")
    print(f"[Q] cambios de signo de la accion de la pinza en TODA la ventana: media {float(ft.mean()):.2f} | con >=3: {int((ft >= 3).sum())}")
    print(f"[Q] cruces de cierre>0.5 por episodio: media {float(cr.mean()):.2f} | con >=3 (cierra, abre y vuelve a cerrar): {int((cr >= 3).sum())}")
    ll, ce = d["llego"][ok], d["cerro"][ok]
    ambos = ll & ce
    print(f"[Q] pasos desde llegar a <{args_cli.cerca} m hasta cerrar: {pct(d['espera'][ok][ambos])} | llegan {int(ll.sum())} | cierran {int(ce.sum())} | sin cerrar en la ventana {int((~ce).sum())}")
    md, os_ = d["mdA"][ok], d["osc"][ok]
    nom = ("j4", "j5", "j6")
    print("[Q] muneca |delta accion| medio por paso: " + " | ".join(f"{nom[i]} media {float(md[:, i].mean()):.3f} p90 {float(torch.quantile(md[:, i], 0.9)):.3f}" for i in range(3)))
    print("[Q] muneca inversiones de sentido por paso: " + " | ".join(f"{nom[i]} media {float(os_[:, i].mean()):.3f} p90 {float(torch.quantile(os_[:, i], 0.9)):.3f}" for i in range(3)))
    esp = d["espera"][ok][ambos]
    med_esp = float(esp.median()) if esp.numel() else float("nan")
    print(f"[QL] {nombre} | vivos {k}/{N} | pinza cerca: media {float(fc.mean()):.2f}, >=3: {int((fc >= 3).sum())} | cruces>=3: {int((cr >= 3).sum())} | espera mediana {med_esp:.0f} | |dA| j4/j5/j6 {float(md[:, 0].mean()):.3f}/{float(md[:, 1].mean()):.3f}/{float(md[:, 2].mean()):.3f} | osc j4/j5/j6 {float(os_[:, 0].mean()):.3f}/{float(os_[:, 1].mean()):.3f}/{float(os_[:, 2].mean()):.3f}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[Q] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, args_cli.semilla_base + r, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[Q] === fin ===")
    env.close()


main()
simulation_app.close()
