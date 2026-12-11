"""8-dic [B]: mide el costo (b) "no bajes sin estar alineado" sobre una politica, SIN entrenar y SIN tocar el cfg.
costo = s(h) * min( max(0, |y_punta - y_inicial_tomate| - tol) / ancho , tope ), solo ANTES del primer agarre.
s(h) = clamp((h_ref - h) / banda, 0, 1), h = z_punta - z_centro_tomate (igual que [V]).
Valores por PASO, SIN peso; se imprime el acumulado con varios pesos candidatos. Solo lectura, sin Newton."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--tol_cm", type=float, default=1.0)
parser.add_argument("--ancho_cm", type=float, default=2.0)
parser.add_argument("--tope", type=float, default=3.0)
parser.add_argument("--h_ref_cm", type=float, default=5.0, help="por encima de esta altura sobre el centro del tomate, s=0")
parser.add_argument("--banda_cm", type=float, default=3.0, help="s=1 cuando h <= h_ref - banda")
parser.add_argument("--pesos", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="pesos candidatos (positivos; se imprimen como costo = -peso x termino)")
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
from xarm6_tasks.recompensas_pinza3 import _cierre, _tensor, _dist_ee_tomate

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
TOL, ANCHO = args_cli.tol_cm / 100.0, args_cli.ancho_cm / 100.0
H_REF, BANDA = args_cli.h_ref_cm / 100.0, args_cli.banda_cm / 100.0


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
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r, cfg_o, cfg_e = SceneEntityCfg("robot"), SceneEntityCfg("object"), SceneEntityCfg("ee_frame")
    cierre = torch.zeros(T, n, device=dev)
    costo = torch.zeros(T, n, device=dev)
    abajo_n = torch.zeros(T, n, device=dev)
    abajo_w = torch.zeros(T, n, device=dev)
    antes_n = torch.zeros(T, n, device=dev)
    ey_w = torch.zeros(T, n, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = _tensor(tomate.data.root_pos_w)[:, :2] - _tensor(robot.data.root_pos_w)[:, :2]
        y0w = _tensor(tomate.data.root_pos_w)[:, 1].clone()
        ya = torch.zeros(n, dtype=torch.bool, device=dev)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            cierre[t] = _cierre(u, cfg_r)
            suj = (_dist_ee_tomate(u, cfg_o, cfg_e) < 0.04) & (cierre[t] > 0.5)
            ya = ya | suj
            antes = (~ya).float()
            tip = _tensor(ee.data.target_pos_w)[..., 0, :]
            tom = _tensor(tomate.data.root_pos_w)
            h = tip[:, 2] - tom[:, 2]
            ey = torch.abs(tip[:, 1] - y0w)
            s = torch.clamp((H_REF - h) / BANDA, min=0.0, max=1.0)
            c = torch.clamp(torch.clamp(ey - TOL, min=0.0) / ANCHO, max=args_cli.tope) * s
            costo[t] = c * antes
            abajo_w[t] = s * antes
            abajo_n[t] = ((s * antes) > 0).float()
            antes_n[t] = antes
            ey_w[t] = ey * s * antes
    hay = (cierre > 0.5).any(0)
    res = dict(vivo=vivo, hay=hay, dy=(p0[:, 1] - NOM[1]) * 100.0, cost_sum=costo.sum(0), cost_peak=costo.max(0).values,
               abajo_n=abajo_n.sum(0), abajo_w=abajo_w.sum(0), antes_n=antes_n.sum(0), ey_w=ey_w.sum(0) * 100.0)
    return {k: v.cpu() for k, v in res.items()}


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    print(f"[B] === {nombre} | vivos {int(v.sum())}/{len(v)} | tol {args_cli.tol_cm} cm, ancho {args_cli.ancho_cm} cm, tope {args_cli.tope}, s(h): 0 a h>={args_cli.h_ref_cm} cm, 1 a h<={args_cli.h_ref_cm - args_cli.banda_cm} cm | valores por paso, sin dt ===")
    zonas = (("dy<-1.5", d["dy"] < -1.5), ("-1.5..3", (d["dy"] >= -1.5) & (d["dy"] < 3.0)), ("dy>3", d["dy"] >= 3.0))
    grupos = (("cierra", d["hay"]), ("NO cierra", ~d["hay"]))
    pesos = " | ".join(f"acum con peso -{w:g}" for w in args_cli.pesos)
    print(f"[B] por zona y grupo: n | pasos antes del agarre | pasos 'abajo' (s>0) | |ey| medio abajo (cm) | costo/paso abajo (sin peso) | pico/paso | con costo>0.5 | costo acum sin peso | {pesos}")
    for nz, mz in zonas:
        for ng, mg in grupos:
            m = v & mz & mg
            n_ = int(m.sum())
            if n_ == 0:
                print(f"[B] {nz} {ng}: 0")
                continue
            cs = d["cost_sum"][m]
            an, aw, ab = d["antes_n"][m], d["abajo_w"][m], d["abajo_n"][m]
            ey = float(d["ey_w"][m].sum()) / max(float(aw.sum()), 1e-6)
            por_paso = float(cs.sum()) / max(float(ab.sum()), 1.0)
            acum_w = " | ".join(f"{-w * float(cs.mean()):.1f}" for w in args_cli.pesos)
            print(f"[B] {nz} {ng}: n {n_} | antes {float(an.mean()):.0f} | abajo {float(ab.mean()):.0f} | ey {ey:.1f} | costo/paso {por_paso:.2f} | pico {float(d['cost_peak'][m].mean()):.2f} | con costo {int((cs > 0.5).sum())} | acum {float(cs.mean()):.1f} | {acum_w}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[B] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[B] === fin ===")
    env.close()


main()
simulation_app.close()
