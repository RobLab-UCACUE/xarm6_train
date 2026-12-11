"""8-dic [G]: prueba de TECHO de una guia para q1 (joint1), SIN entrenar. Suma a la accion de joint1 una guia proporcional al
error angular tomate-punta (vistos desde la base), solo ANTES del primer agarre. guia = g * clip(err_rad / 0.05, -1, 1).
lado 'ambos' o 'neg' (solo cuando el tomate esta a la derecha, err<0). Mide cierres, empuje, inclinacion y altura. Solo lectura."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--guias", type=str, default="ambos:0.5,ambos:1,neg:0.5,neg:1", help="lista lado:ganancia; la corrida sin guia siempre va primero")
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
from xarm6_tasks.recompensas_pinza3 import _cierre, _tensor, _dist_ee_tomate, pinza_hacia_abajo

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
RAD2DEG = 57.29578
CONFIGS = [("sin guia", "ambos", 0.0)] + [(f"{x.split(':')[0]} g={x.split(':')[1]}", x.split(":")[0], float(x.split(":")[1])) for x in args_cli.guias.split(",")]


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


def rollout(env, u, mlp, lado, g, semilla, n, T):
    robot, ee, tomate = u.scene["robot"], u.scene["ee_frame"], u.scene["object"]
    dev = u.device
    cfg_r, cfg_o, cfg_e = SceneEntityCfg("robot"), SceneEntityCfg("object"), SceneEntityCfg("ee_frame")
    torch.manual_seed(semilla)
    cierre = torch.zeros(T, n, device=dev)
    suj = torch.zeros(T, n, dtype=torch.bool, device=dev)
    incl = torch.zeros(T, n, device=dev)
    tomxy = torch.zeros(T, n, 2, device=dev)
    tomz = torch.zeros(T, n, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        root0 = _tensor(robot.data.root_pos_w)[:, :2]
        tom0 = _tensor(tomate.data.root_pos_w)
        xy0, z0 = tom0[:, :2].clone(), tom0[:, 2].clone()
        dy = (tom0[:, 1] - root0[:, 1] - NOM[1]) * 100.0
        ya = torch.zeros(n, dtype=torch.bool, device=dev)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            a = mlp(o).clone()
            if g > 0.0:
                root = _tensor(robot.data.root_pos_w)[:, :2]
                tip = _tensor(ee.data.target_pos_w)[..., 0, :2] - root
                tom = _tensor(tomate.data.root_pos_w)[:, :2] - root
                err = torch.atan2(tom[:, 1], tom[:, 0]) - torch.atan2(tip[:, 1], tip[:, 0])
                ag = torch.clamp(err / 0.05, min=-1.0, max=1.0)
                if lado == "neg":
                    ag = torch.clamp(ag, max=0.0)
                a[:, 0] += g * ag * (~ya).float()
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            cierre[t] = _cierre(u, cfg_r)
            s = (_dist_ee_tomate(u, cfg_o, cfg_e) < 0.04) & (cierre[t] > 0.5)
            suj[t] = s
            ya = ya | s
            cosv = pinza_hacia_abajo(u, eje_local=(0.0, 0.0, 1.0), potencia=1.0, ee_frame_cfg=cfg_e)
            incl[t] = torch.rad2deg(torch.acos(torch.clamp(cosv, 0.0, 1.0)))
            tt = _tensor(tomate.data.root_pos_w)
            tomxy[t], tomz[t] = tt[:, :2], tt[:, 2]
    ar = torch.arange(n, device=dev)
    hay = (cierre > 0.5).any(0)
    tcl = (cierre > 0.5).int().argmax(0)
    tid = torch.where(hay, tcl, torch.full_like(tcl, T - 1))
    disp = torch.linalg.norm(tomxy[tid, ar] - xy0, dim=1) * 100.0
    tsj = suj.int().argmax(0)
    alt = (tomz[T - 1] - z0) * 100.0
    lev = hay & (alt > 5.0)
    tuer = lev & ((incl[T - 1] - incl[tsj, ar]) > 5.0)
    res = dict(vivo=vivo, dy=dy, hay=hay, pasos=(tcl + 1).float(), disp=disp, incl_cl=incl[tcl, ar], incl_fin=incl[T - 1],
               alt=alt, lev=lev, tuer=tuer)
    return {k: v.cpu() for k, v in res.items()}


def med(x):
    return float(torch.quantile(x.float(), 0.5)) if len(x) else float("nan")


def rango(x):
    if len(x) == 0:
        return "n/a"
    q = torch.quantile(x.float(), torch.tensor([0.1, 0.5, 0.9]))
    return f"{float(q[1]):.1f} ({float(q[0]):.1f}..{float(q[2]):.1f})"


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    zonas = (("dy<-1.5", d["dy"] < -1.5), ("centro", (d["dy"] >= -1.5) & (d["dy"] < 3.0)), ("dy>3", d["dy"] >= 3.0))
    partes = []
    for nz, mz in zonas:
        m = v & mz
        partes.append(f"{nz} {int((m & d['hay']).sum())}/{int(m.sum())}")
    tot = f"total {int((v & d['hay']).sum())}/{int(v.sum())}"
    lev = v & d["lev"]
    print(f"[G] {nombre} | vivos {int(v.sum())}/{len(v)} | cierran: " + " · ".join(partes) + f" · {tot} | levantados {int(lev.sum())} | se tuercen {int((v & d['tuer']).sum())}")
    cl = v & d["hay"]
    print(f"[G]    incl al cierre {rango(d['incl_cl'][cl])} | incl final (levantados) {rango(d['incl_fin'][lev])} | altura final cm {rango(d['alt'][lev])}")
    for nz, mz in zonas:
        m = v & mz & d["hay"]
        mv = int((d["disp"][m] > 1.0).sum())
        print(f"[G]    {nz} cierran: n {int(m.sum())} | pasos hasta cierre mediana {med(d['pasos'][m]):.0f} | tomate movido >1 cm: {mv}/{int(m.sum())} | desplazamiento mediana {med(d['disp'][m]):.2f} cm")
    m = v & (d["dy"] < -1.5) & ~d["hay"]
    print(f"[G]    dy<-1.5 NO cierran: n {int(m.sum())} | desplazamiento mediana {med(d['disp'][m]):.1f} cm")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[G] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        print(f"[G] === {mm} | guia q1: g * clip(error_angular/0.05, -1, 1), solo antes del primer agarre | VALIDACION: 'sin guia' debe dar incl cierre ~3.5 y final ~2.2 (9398 control, [I] con C=8) ===")
        for nombre, lado, g in CONFIGS:
            rs = [rollout(env, u, mlp, lado, g, 1000 + r, n, T) for r in range(args_cli.reps)]
            resumen(nombre, rs)
    print("[G] === fin ===")
    env.close()


main()
simulation_app.close()
