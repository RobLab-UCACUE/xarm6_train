"""14-dic: copia de diagnostico_acercamiento.py (original intacto) con:
 - error RADIAL (er) y TANGENCIAL (et) con signo respecto a la base, en vez de solo x/y del mundo
     er > 0: el tomate esta mas lejos que la punta (punta corta); er < 0: la punta paso al tomate (se paso).
     et: componente perpendicular al radio.
 - por episodio: si ALGUNA vez se cumplio cada condicion de la regla de cierre automatico
     A = dxy < auto_dxy | B = 0 < ez < auto_dz_max (punta bajo el centro) | P = A y B a la vez | C = P y incl < auto_incl_max_deg
 - 'se pasa': minimo de er mientras la punta esta por debajo de la parte superior del tomate (ez > -3.5 cm).
Solo lectura (sin Newton, sin entrenar). Salida con etiqueta [E]. Semilla base por defecto 3000 (como la evaluacion principal)."""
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
ALTURA_TOMATE_CM = 3.5  # radio del tomate: la punta esta "baja" si ez > -3.5 (por debajo de la parte superior)
UMBRAL_PASA_CM = 1.5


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
    ga = u.cfg.actions.gripper_action
    dxy_max = float(ga.auto_dxy) * 100.0
    dz_min = float(ga.auto_dz_min) * 100.0
    dz_max = float(ga.auto_dz_max) * 100.0
    incl_max = float(ga.auto_incl_max_deg)
    torch.manual_seed(semilla)
    cfg_o, cfg_e, cfg_r = SceneEntityCfg("object"), SceneEntityCfg("ee_frame"), SceneEntityCfg("robot")
    reg = {k: torch.zeros(T, n, device=dev) for k in ("ex", "ey", "ez", "er", "et", "dist", "cierre", "lift", "tilt")}
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        ang = torch.rad2deg(torch.atan2(p0[:, 1], p0[:, 0]))
        r0 = torch.linalg.norm(p0, dim=1) * 100.0
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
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
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
    ar = torch.arange(n, device=dev)
    im = reg["dist"].argmin(0)
    gm = lambda k: reg[k][im, ar]
    dxy = torch.sqrt(reg["ex"] ** 2 + reg["ey"] ** 2)
    xy_ok = dxy < dxy_max
    z_ok = (reg["ez"] > dz_min) & (reg["ez"] < dz_max)
    pos_ok = xy_ok & z_ok
    cierra_ok = pos_ok & (reg["tilt"] < incl_max)
    bajo = reg["ez"] > -ALTURA_TOMATE_CM
    er_bajo = torch.where(bajo, reg["er"], torch.full_like(reg["er"], float("nan")))
    er_bajo_inf = torch.where(bajo, reg["er"], torch.full_like(reg["er"], 1e9))
    min_er_bajo = er_bajo_inf.min(0).values
    t_min_er_bajo = er_bajo_inf.argmin(0).float()
    min_er_bajo = torch.where(min_er_bajo > 1e8, torch.full_like(min_er_bajo, float("nan")), min_er_bajo)
    res = dict(dy=dy, ang=ang, r0=r0, vivo=vivo, lev=reg["lift"][-1] > UMBRAL, hay=(reg["cierre"] > 0.5).any(0),
               tm=im.float(), er_m=gm("er"), et_m=gm("et"), ez_m=gm("ez"), tilt_m=gm("tilt"),
               mind=reg["dist"].min(0).values * 100.0,
               A=xy_ok.any(0), B=z_ok.any(0), P=pos_ok.any(0), C=cierra_ok.any(0),
               min_er_bajo=min_er_bajo, t_min_er_bajo=t_min_er_bajo, hubo_bajo=bajo.any(0))
    res["cfg"] = torch.tensor([dxy_max, dz_min, dz_max, incl_max]).expand(n, 4).clone()
    return {k: v.cpu() for k, v in res.items()}


def media(x, m):
    return float(x[m].mean()) if int(m.sum()) > 0 else float("nan")


def mediana(x, m):
    xs = x[m]
    xs = xs[~torch.isnan(xs)]
    return float(xs.median()) if xs.numel() > 0 else float("nan")


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    c = d["cfg"][0]
    print(f"[E] === {nombre} | vivos {int(v.sum())}/{len(v)} | ventana de cierre: dxy<{c[0]:.2f} cm, {c[1]:.2f}<ez<{c[2]:.2f} cm, incl<{c[3]:.1f} deg ===")
    print("[E] er = radial (+: punta corta, -: punta paso al tomate); et = tangencial; ez>0 = punta bajo el centro. Valores en cm, tomate-pinza.")
    zonas = (("dy<-1.5", d["dy"] < -1.5), ("-1.5..3", (d["dy"] >= -1.5) & (d["dy"] < 3.0)), ("dy>3", d["dy"] >= 3.0))
    grupos = (("levantados", d["lev"]), ("NO levantados", ~d["lev"]))
    print("[E] CONDICIONES ALGUNA VEZ: n | A dxy ok | B altura ok | P A y B a la vez | C P y incl ok (= deberia cerrar) | pasan >1,5 cm (er<-1,5 con punta baja) | pasan >3 cm | er medio | et medio | min er bajo (mediana)")
    for nz, mz in zonas:
        for no, mo in grupos:
            m = v & mz & mo
            n_ = int(m.sum())
            if n_ == 0:
                print(f"[E] {nz} {no}: 0")
                continue
            pas15 = int((m & (d["min_er_bajo"] < -UMBRAL_PASA_CM)).sum())
            pas3 = int((m & (d["min_er_bajo"] < -3.0)).sum())
            print(f"[E] {nz} {no}: n {n_} | A {int((m & d['A']).sum())} | B {int((m & d['B']).sum())} | P {int((m & d['P']).sum())} | C {int((m & d['C']).sum())} | pasan>1.5 {pas15} | pasan>3 {pas3} | er {media(d['er_m'], m):+.2f} | et {media(d['et_m'], m):+.2f} | min_er_bajo {mediana(d['min_er_bajo'], m):+.2f}")
    mf = v & (d["dy"] < -1.5) & ~d["lev"]
    ids = torch.nonzero(mf).flatten()
    print(f"[E] POR EPISODIO dy<-1.5 NO levantados ({len(ids)}): dy | ang | r0 | paso mayor acerc | er | et | ez | incl | dist min | min er bajo | paso | A B P C | cerro")
    for i in ids.tolist():
        fl = "".join(("1" if bool(d[k][i]) else "0") for k in ("A", "B", "P", "C"))
        print(f"[E]   {float(d['dy'][i]):+.1f} | {float(d['ang'][i]):+.0f} | {float(d['r0'][i]):.1f} | {int(d['tm'][i])} | {float(d['er_m'][i]):+.2f} | {float(d['et_m'][i]):+.2f} | {float(d['ez_m'][i]):+.2f} | {float(d['tilt_m'][i]):.1f} | {float(d['mind'][i]):.2f} | {float(d['min_er_bajo'][i]):+.2f} | {int(d['t_min_er_bajo'][i])} | {fl} | {int(bool(d['hay'][i]))}")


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
            print(f"[E] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, args_cli.semilla_base + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[E] === fin ===")
    env.close()


main()
simulation_app.close()
