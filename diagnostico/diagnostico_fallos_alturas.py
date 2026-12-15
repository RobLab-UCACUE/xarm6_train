"""15-dic: copia de diagnostico_acercamiento_signo.py (original intacto) que lista TODOS los episodios NO levantados
(cualquier zona de dy) con: posicion inicial (dy, angulo, r0), paso de cierre, inclinacion 10 pasos antes y al cierre,
desplazamiento del tomate (hasta el cierre, o hasta el final si nunca cierra), altura final/maxima, acercamiento maximo
y banderas A/B/P/C de la regla de cierre automatico.
 A = dxy < auto_dxy | B = 0 < ez < auto_dz_max (punta bajo el centro) | P = A y B a la vez | C = P y incl < auto_incl_max_deg
Ademas imprime, para TODOS los episodios vivos, percentiles 10/50/90 de r0, |angulo| y dy (para comparar con los fallos).
Solo lectura (sin Newton, sin entrenar). Salida con etiqueta [F]. Semilla base por defecto 3000 (como etapa.sh evaluar)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--semilla_base", type=int, default=3000)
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


def rollout(env, u, mlp, T, semilla, eje, n):
    robot, tomate = u.scene["robot"], u.scene["object"]
    dev = u.device
    ga = u.cfg.actions.gripper_action
    dxy_max = float(ga.auto_dxy) * 100.0
    dz_min = float(ga.auto_dz_min) * 100.0
    dz_max = float(ga.auto_dz_max) * 100.0
    incl_max = float(ga.auto_incl_max_deg)
    torch.manual_seed(semilla)
    cfg_o, cfg_e, cfg_r = SceneEntityCfg("object"), SceneEntityCfg("ee_frame"), SceneEntityCfg("robot")
    reg = {k: torch.zeros(T, n, device=dev) for k in ("ex", "ey", "ez", "er", "et", "dist", "cierre", "lift", "tilt", "dsp")}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        banda = z0 > 0.08
        tm = torch.full((n,), -1, dtype=torch.long, device=dev)
        dy = (p0[:, 1] - NOM[1]) * 100.0
        ang = torch.rad2deg(torch.atan2(p0[:, 1], p0[:, 0]))
        r0 = torch.linalg.norm(p0, dim=1) * 100.0
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            tm = torch.where(vivo & (term | trunc), torch.full_like(tm, t), tm)
            vivo &= ~(term | trunc)
            ee = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            tp = tomate.data.root_pos_w.torch
            base = robot.data.root_pos_w.torch[:, :2]
            rel = tp[:, :2] - ee[:, :2]
            rad = tp[:, :2] - base
            rhat = rad / torch.linalg.norm(rad, dim=1, keepdim=True).clamp_min(1e-6)
            that = torch.stack([-rhat[:, 1], rhat[:, 0]], dim=1)
            reg["ex"][t] = rel[:, 0] * 100.0
            reg["ey"][t] = rel[:, 1] * 100.0
            reg["ez"][t] = (tp[:, 2] - ee[:, 2]) * 100.0
            reg["er"][t] = (rel * rhat).sum(1) * 100.0
            reg["et"][t] = (rel * that).sum(1) * 100.0
            reg["dist"][t] = _dist_ee_tomate(u, cfg_o, cfg_e)
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["lift"][t] = tp[:, 2] - z0
            reg["dsp"][t] = torch.linalg.norm(rad - p0, dim=1) * 100.0
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
    ar = torch.arange(n, device=dev)
    im = reg["dist"].argmin(0)
    gm = lambda k: reg[k][im, ar]
    dxy = torch.sqrt(reg["ex"] ** 2 + reg["ey"] ** 2)
    xy_ok = dxy < dxy_max
    z_ok = (reg["ez"] > dz_min) & (reg["ez"] < dz_max)
    pos_ok = xy_ok & z_ok
    cierra_ok = pos_ok & (reg["tilt"] < incl_max)
    cierre_b = reg["cierre"] > 0.5
    hay = cierre_b.any(0)
    primer = cierre_b.float().argmax(0)
    tc = torch.where(hay, primer, torch.full_like(primer, -1))
    tc_i = tc.clamp_min(0)
    t10 = (tc_i - 10).clamp_min(0)
    fin_i = torch.where(hay, tc_i, torch.full_like(tc_i, T - 1))
    res = dict(dy=dy, ang=ang, r0=r0, vivo=vivo, lev=reg["lift"][-1] > UMBRAL, hay=hay,
               tc=tc.float(), tilt10=reg["tilt"][t10, ar], tilt_c=reg["tilt"][tc_i, ar],
               desp=reg["dsp"][fin_i, ar], desp_max=reg["dsp"].max(0).values,
               alt_fin=reg["lift"][-1] * 100.0, alt_max=reg["lift"].max(0).values * 100.0,
               mind=reg["dist"].min(0).values * 100.0,
               er_m=gm("er"), et_m=gm("et"), ez_m=gm("ez"),
               A=xy_ok.any(0), B=z_ok.any(0), P=pos_ok.any(0), C=cierra_ok.any(0), banda=banda, tm=tm)
    res["cfg"] = torch.tensor([dxy_max, dz_min, dz_max, incl_max]).expand(n, 4).clone()
    return {k: v.cpu() for k, v in res.items()}


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    c = d["cfg"][0]
    print(f"[F] === {nombre} | vivos {int(v.sum())}/{len(v)} | ventana de cierre: dxy<{c[0]:.2f} cm, {c[1]:.2f}<ez<{c[2]:.2f} cm, incl<{c[3]:.1f} deg ===")
    print(f"[F] levantados {int((v & d['lev']).sum())} | cierran alguna vez {int((v & d['hay']).sum())} | cierran sin levantar {int((v & d['hay'] & ~d['lev']).sum())} | nunca cierran {int((v & ~d['hay']).sum())}")
    for nom_s, ms in (("BANDA", d["banda"]), ("MESA", ~d["banda"])):
        vs = v & ms
        print(f"[F] {nom_s}: episodios {int(ms.sum())} | vivos {int(vs.sum())} | levantados {int((vs & d['lev']).sum())} | cierran sin levantar {int((vs & d['hay'] & ~d['lev']).sum())} | nunca cierran {int((vs & ~d['hay']).sum())}")
    muertos = torch.nonzero(~v).flatten()
    print(f"[F] NO vivos (terminaron antes de tiempo): {len(muertos)} | sup | dy | ang | r0 | paso en que terminaron")
    for i in muertos.tolist():
        print(f"[F]   {'B' if bool(d['banda'][i]) else 'M'} | {float(d['dy'][i]):+.1f} | {float(d['ang'][i]):+.0f} | {float(d['r0'][i]):.1f} | {int(d['tm'][i])}")
    q = torch.tensor([0.1, 0.5, 0.9])
    for nom, x in (("r0 (cm)", d["r0"]), ("|ang| (deg)", d["ang"].abs()), ("dy (cm)", d["dy"])):
        p = torch.quantile(x[v], q)
        print(f"[F] TODOS los vivos, {nom}: p10 {float(p[0]):.1f} | mediana {float(p[1]):.1f} | p90 {float(p[2]):.1f}")
    mf = v & ~d["lev"]
    ids = torch.nonzero(mf).flatten()
    ids = ids[torch.argsort(d["dy"][ids])]
    print(f"[F] POR EPISODIO NO levantados ({len(ids)}): sup | dy | ang | r0 | paso cierre (-1 nunca) | incl 10 antes | incl cierre | desp tomate hasta cierre o final (cm) | desp max (cm) | alt final (cm) | alt max (cm) | dist min (cm) | er | et | ez | A B P C")
    for i in ids.tolist():
        fl = "".join(("1" if bool(d[k][i]) else "0") for k in ("A", "B", "P", "C"))
        print(f"[F]   {'B' if bool(d['banda'][i]) else 'M'} | {float(d['dy'][i]):+.1f} | {float(d['ang'][i]):+.0f} | {float(d['r0'][i]):.1f} | {int(d['tc'][i])} | {float(d['tilt10'][i]):.1f} | {float(d['tilt_c'][i]):.1f} | {float(d['desp'][i]):.2f} | {float(d['desp_max'][i]):.2f} | {float(d['alt_fin'][i]):.2f} | {float(d['alt_max'][i]):.2f} | {float(d['mind'][i]):.2f} | {float(d['er_m'][i]):+.2f} | {float(d['et_m'][i]):+.2f} | {float(d['ez_m'][i]):+.2f} | {fl}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[F] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, args_cli.semilla_base + r, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[F] === fin ===")
    env.close()


main()
simulation_app.close()
