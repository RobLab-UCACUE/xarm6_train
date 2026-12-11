"""4-dic [V]: ¿como se acerca la punta al tomate? Solo lectura, sin Newton, sin entrenar.
(1) LLEGADA: primer paso (hasta el cierre) con la punta a <= h_cm sobre el centro del tomate; error horizontal ahi.
(2) CONTACTO: primer paso (hasta el cierre) en que el tomate se ha movido > umbral_mov_cm; altura de la punta sobre el
    centro del tomate, error horizontal y velocidad de la punta en ese instante.
Convenciones: h = z_punta - z_centro_tomate (cm, + = punta por encima). error horizontal = |xy_tomate - xy_punta| (cm)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--h_cm", type=float, default=5.0, help="altura de la punta sobre el centro del tomate que cuenta como 'llego arriba'")
parser.add_argument("--exy_cm", type=float, default=2.0, help="error horizontal (cm) que cuenta como alineado")
parser.add_argument("--umbral_mov_cm", type=float, default=0.5, help="desplazamiento del tomate (cm) que cuenta como contacto")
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
from xarm6_tasks.recompensas_pinza3 import _cierre, _tensor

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


def primero(mask):
    """mask [T, n] -> (hay [n], indice del primer True [n])."""
    hay = mask.any(0)
    idx = mask.float().argmax(0)
    return hay, idx


def rollout(env, u, mlp, T, semilla, n):
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    cierre = torch.zeros(T, n, device=dev)
    tip = torch.zeros(T, n, 3, device=dev)
    tom = torch.zeros(T, n, 3, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0w = _tensor(tomate.data.root_pos_w)[:, :2].clone()
        p0rel = p0w - _tensor(robot.data.root_pos_w)[:, :2]
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            cierre[t] = _cierre(u, cfg_r)
            tip[t] = _tensor(ee.data.target_pos_w)[..., 0, :]
            tom[t] = _tensor(tomate.data.root_pos_w)
    ar = torch.arange(n, device=dev)
    tt = torch.arange(T, device=dev)[:, None]
    cerr = cierre > 0.5
    hay_c, tc = primero(cerr)
    tc = torch.where(hay_c, tc, torch.full((n,), T - 1, dtype=torch.long, device=dev))
    previo = tt <= tc[None, :]
    h = (tip[:, :, 2] - tom[:, :, 2]) * 100.0
    ev = (tom[:, :, :2] - tip[:, :, :2]) * 100.0
    exy = torch.linalg.norm(ev, dim=2)
    disp = torch.linalg.norm(tom[:, :, :2] - p0w[None], dim=2) * 100.0
    # (1) llegada
    hay_top, t_top = primero((h <= args_cli.h_cm) & previo)
    # (2) contacto
    hay_mov, t_mov = primero((disp > args_cli.umbral_mov_cm) & previo)
    tp = torch.clamp(t_mov - 3, min=0)
    dt = torch.clamp(t_mov - tp, min=1).float()
    vxy = torch.linalg.norm(tip[t_mov, ar, :2] - tip[tp, ar, :2], dim=1) * 100.0 / dt
    vz = (tip[t_mov, ar, 2] - tip[tp, ar, 2]) * 100.0 / dt
    res = dict(vivo=vivo, hay=hay_c, dy=(p0rel[:, 1] - NOM[1]) * 100.0,
               hay_top=hay_top, t_top=t_top.float(), exy_top=exy[t_top, ar], ex_top=ev[t_top, ar, 0].abs(), ey_top=ev[t_top, ar, 1].abs(),
               hay_mov=hay_mov, t_mov=t_mov.float(), h_mov=h[t_mov, ar], exy_mov=exy[t_mov, ar], vxy_mov=vxy, vz_mov=vz)
    return {k: v.cpu() for k, v in res.items()}


def med(x):
    return float(x.median()) if x.numel() > 0 else float("nan")


def p90(x):
    return float(torch.quantile(x.float(), 0.9)) if x.numel() > 0 else float("nan")


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    v = d["vivo"]
    print(f"[V] === {nombre} | vivos {int(v.sum())}/{len(v)} | llegada: punta <= {args_cli.h_cm:.1f} cm sobre el centro del tomate; alineado: error horizontal <= {args_cli.exy_cm:.1f} cm; contacto: tomate movido > {args_cli.umbral_mov_cm:.1f} cm ===")
    zonas = (("dy<-1.5", d["dy"] < -1.5), ("-1.5..3", (d["dy"] >= -1.5) & (d["dy"] < 3.0)), ("dy>3", d["dy"] >= 3.0), ("todos", d["dy"] > -1e9))
    grupos = (("cierra", d["hay"]), ("NO cierra", ~d["hay"]))
    for nz, mz in zonas:
        for ng, mg in grupos:
            m = v & mz & mg
            n_ = int(m.sum())
            if n_ == 0:
                print(f"[V] {nz} {ng}: 0")
                continue
            mt = m & d["hay_top"]
            k = int(mt.sum())
            if k > 0:
                des = int((mt & (d["exy_top"] > args_cli.exy_cm)).sum())
                print(f"[V] {nz} {ng}: n {n_} | LLEGADA arriba {k} | paso {med(d['t_top'][mt]):.0f} | error horiz cm med {med(d['exy_top'][mt]):.1f} p90 {p90(d['exy_top'][mt]):.1f} | |ex| med {med(d['ex_top'][mt]):.1f} | |ey| med {med(d['ey_top'][mt]):.1f} | desalineados {des}")
            else:
                print(f"[V] {nz} {ng}: n {n_} | LLEGADA arriba 0")
            mm = m & d["hay_mov"]
            j = int(mm.sum())
            if j > 0:
                print(f"[V] {nz} {ng}: CONTACTO (tomate movido antes del cierre) {j} de {n_} | paso {med(d['t_mov'][mm]):.0f} | altura punta sobre el centro cm med {med(d['h_mov'][mm]):.1f} | error horiz cm med {med(d['exy_mov'][mm]):.1f} | vel horiz cm/paso med {med(d['vxy_mov'][mm]):.2f} | vel vertical cm/paso med {med(d['vz_mov'][mm]):+.2f} (negativo = bajando)")
            else:
                print(f"[V] {nz} {ng}: CONTACTO 0 de {n_}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[V] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[V] === fin ===")
    env.close()


main()
simulation_app.close()
