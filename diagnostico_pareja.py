"""4-dic [P]: mide la pareja (costo de empuje + premio de alineacion lateral) sobre una politica, SIN entrenar.
Despues de cada paso llama a las dos funciones y guarda costo y premio ya multiplicados por su peso (leido del cfg).
Valores por PASO (peso x termino, sin dt). Solo lectura, sin Newton."""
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
from xarm6_tasks.recompensas_pinza3 import _cierre, _tensor, desplazamiento_antes_agarre, alineacion_lateral_antes_agarre

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)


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


def rollout(env, u, mlp, T, semilla, n, w_c, w_p):
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    cierre = torch.zeros(T, n, device=dev)
    c = torch.zeros(T, n, device=dev)
    a = torch.zeros(T, n, device=dev)
    act = torch.zeros(T, n, device=dev)
    tipy = torch.zeros(T, n, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = _tensor(tomate.data.root_pos_w)[:, :2] - _tensor(robot.data.root_pos_w)[:, :2]
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            cierre[t] = _cierre(u, cfg_r)
            c[t] = w_c * desplazamiento_antes_agarre(u)
            a[t] = w_p * alineacion_lateral_antes_agarre(u)
            act[t] = (~u._pe_costo_ya).float()
            tipy[t] = _tensor(ee.data.target_pos_w)[..., 0, :][:, 1] - _tensor(robot.data.root_pos_w)[:, 1]
        y0rel = u._pe_costo_xy0[:, 1] - _tensor(robot.data.root_pos_w)[:, 1]
    hay = (cierre > 0.5).any(0)
    res = dict(vivo=vivo, hay=hay, dy=(p0[:, 1] - NOM[1]) * 100.0, p0y=p0[:, 1] * 100.0, y0rel=y0rel * 100.0,
               tipy0=tipy[0] * 100.0, cost_sum=c.sum(0), prem_sum=a.sum(0), act_n=act.sum(0), cost_peak=c.min(0).values)
    return {k: v.cpu() for k, v in res.items()}


def resumen(nombre, rs, w_c, w_p):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    print(f"[P] === {nombre} | vivos {int(v.sum())}/{len(v)} | pesos: costo {w_c}, premio {w_p} (valores por paso, sin dt) ===")
    corr = float(torch.corrcoef(torch.stack([d["dy"][v], d["y0rel"][v]]))[0, 1])
    dif = float((d["y0rel"][v] - d["p0y"][v]).abs().max())
    print(f"[P] EJE: corr(dy, y0 guardada por el termino) = {corr:.3f} | max |y0 guardada - y0 medida| = {dif:.2f} cm")
    ty = d["tipy0"][v]
    print(f"[P] punta en t=0 respecto a la base (y, cm): min {float(ty.min()):.1f} | media {float(ty.mean()):.1f} | max {float(ty.max()):.1f}")
    zonas = (("dy<-1.5", d["dy"] < -1.5), ("-1.5..3", (d["dy"] >= -1.5) & (d["dy"] < 3.0)), ("dy>3", d["dy"] >= 3.0))
    grupos = (("cierra", d["hay"]), ("NO cierra", ~d["hay"]))
    print("[P] por zona y grupo: n | pasos activos | costo acum | costo/paso activo | costo pico/paso | con costo<-0.1 | premio acum | premio/paso activo")
    for nz, mz in zonas:
        for ng, mg in grupos:
            m = v & mz & mg
            n_ = int(m.sum())
            if n_ == 0:
                print(f"[P] {nz} {ng}: 0")
                continue
            cs, ps, an = d["cost_sum"][m], d["prem_sum"][m], d["act_n"][m]
            den = max(float(an.sum()), 1.0)
            print(f"[P] {nz} {ng}: n {n_} | activos {float(an.mean()):.0f} | costo acum {float(cs.mean()):.1f} | costo/paso {float(cs.sum()) / den:.2f} | pico {float(d['cost_peak'][m].mean()):.2f} | con costo {int((cs < -0.1).sum())} | premio acum {float(ps.mean()):.1f} | premio/paso {float(ps.sum()) / den:.2f}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    w_c = float(cfg.rewards.empuje_tomate.weight)
    w_p = float(cfg.rewards.alineacion_lateral.weight)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[P] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, n, w_c, w_p) for r in range(args_cli.reps)]
        resumen(mm, rs, w_c, w_p)
    print("[P] === fin ===")
    env.close()


main()
simulation_app.close()
