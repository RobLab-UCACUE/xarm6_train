"""2-dic: que hace la politica en los 10 pasos previos al DISPARO de la regla de cierre automatico
(primer paso con la punta en la zona de cierre: dxy < auto_dxy y auto_dz_min < dz < auto_dz_max).
Solo lectura: sin Newton, sin entrenar. cargar_mlp/inclinacion copiados de diagnostico_inclinacion_absoluta.py."""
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
from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo, _cierre

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
OFFS = (-10, -8, -6, -4, -2, -1, 0)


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


def params_cierre(u):
    """Busca en u.cfg.actions el termino que tenga auto_dxy; si no, usa los valores por defecto del cfg de la accion."""
    p = dict(auto_dxy=0.015, auto_dz_min=0.0, auto_dz_max=0.03)
    fuente = "DEFECTO de AcoplePinza3Cfg (no se leyo de la tarea)"
    acc = getattr(u.cfg, "actions", None)
    if acc is not None:
        for nombre, t in vars(acc).items():
            if hasattr(t, "auto_dxy"):
                p = {k: float(getattr(t, k)) for k in p}
                fuente = f"u.cfg.actions.{nombre}"
                break
    return p, fuente


def rollout(env, u, mlp, T, semilla, eje, n, p):
    robot, tomate, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    dev = u.device
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    nq = robot.data.joint_pos.torch.shape[1]
    reg = {k: torch.zeros(T, n, device=dev) for k in ("cierre", "tilt", "dz", "dxy", "zp", "zona")}
    q = torch.zeros(T, n, nq, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            punta = ee.data.target_pos_w.torch[..., 0, :]
            d = tomate.data.root_pos_w.torch - punta
            dxy = torch.linalg.norm(d[:, :2], dim=1)
            dz = d[:, 2]  # >0: punta por debajo del centro del tomate
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
            reg["dz"][t] = dz * 100.0
            reg["dxy"][t] = dxy * 100.0
            reg["zp"][t] = (punta[:, 2] - robot.data.root_pos_w.torch[:, 2]) * 100.0
            reg["zona"][t] = ((dxy < p["auto_dxy"]) & (dz > p["auto_dz_min"]) & (dz < p["auto_dz_max"])).float()
            q[t] = torch.rad2deg(robot.data.joint_pos.torch)
    out = {k: v.T for k, v in reg.items()}
    out["q"] = q.permute(1, 0, 2)
    out["vivo"] = vivo
    return {k: v.cpu() for k, v in out.items()}


def esc(x):
    x = x.float()
    qs = torch.quantile(x, torch.tensor([0.1, 0.9]))
    return f"{float(x.median()):.1f} ({float(qs[0]):.1f}..{float(qs[1]):.1f})"


def corr(a, b):
    a = a.float() - a.float().mean()
    b = b.float() - b.float().mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-9))


def resumen(mm, rs, nombres, ids):
    cat = lambda k: torch.cat([r[k] for r in rs], dim=0)
    vivo, tilt, cierre = cat("vivo"), cat("tilt"), cat("cierre")
    zona = cat("zona") > 0.5
    dz, dxy, zp, q = cat("dz"), cat("dxy"), cat("zp"), cat("q")
    N, T = tilt.shape
    cer = cierre > args_cli.umbral_cierre
    cerro = cer.any(1)
    t_c = cer.float().argmax(1)
    hay = zona.any(1)
    t_r = zona.float().argmax(1)
    base = vivo & cerro
    ok = base & hay & (t_r >= 10)
    print(f"[P] {mm} | episodios {N} | vivos {int(vivo.sum())} | cierran {int(base.sum())} | "
          f"cierran y pasan por la zona {int((base & hay).sum())} | usados (disparo en paso >= 10) {int(ok.sum())}")
    if int(ok.sum()) < 5:
        print(f"[P] {mm}: muy pocos, no se calcula")
        return
    idx = t_r[ok, None] + torch.arange(-10, 1)[None]  # (m, 11): pasos t_r-10 ... t_r
    nq = q.shape[2]
    tw = tilt[ok].gather(1, idx)
    trig = tw[:, -1]

    def g(x, col):
        return x[ok].gather(1, idx[:, col:col + 1])[:, 0]

    def gq(col):
        return q[ok].gather(1, idx[:, col][:, None, None].expand(-1, 1, nq))[:, 0, :]

    for k in OFFS:
        c = k + 10
        qq = gq(c)
        js = " ".join(f"{nombres[i]} {float(qq[:, i].median()):.1f}" for i in ids)
        print(f"[P] {mm} | paso {k:+d} | incl {esc(g(tilt, c))} | dz {float(g(dz, c).median()):.1f} cm | "
              f"dxy {float(g(dxy, c).median()):.1f} cm | z punta {float(g(zp, c).median()):.1f} cm | {js}")
    q0, q1 = gq(0), gq(10)
    dj = " ".join(f"{nombres[i]} {float((q1[:, i] - q0[:, i]).median()):+.1f}" for i in ids)
    print(f"[P] {mm} | cambio de articulaciones (disparo - 10 pasos antes, mediana, grados): {dj}")
    print(f"[P] {mm} | incl al disparo {esc(trig)} | > 5: {float((trig > 5).float().mean()):.2f} | "
          f"> 10: {float((trig > 10).float().mean()):.2f} | > 15: {float((trig > 15).float().mean()):.2f}")
    print(f"[P] {mm} | cambio de incl en la ventana (disparo - 10 pasos antes) {esc(trig - tw[:, 0])} | "
          f"incl minima en la ventana {esc(tw.min(1).values)}")
    print(f"[P] {mm} | estaba < 10 en algun paso de la ventana y dispara > 10: "
          f"{float(((tw.min(1).values < 10) & (trig > 10)).float().mean()):.2f} | "
          f"estaba < 5 en algun paso y dispara > 10: {float(((tw.min(1).values < 5) & (trig > 10)).float().mean()):.2f}")
    print(f"[P] {mm} | pasos entre disparo y placa > {args_cli.umbral_cierre} {esc((t_c - t_r)[ok])}")
    print(f"[P] {mm} | correlacion incl al disparo con: dz {corr(trig, g(dz, 10)):+.2f} | dxy {corr(trig, g(dxy, 10)):+.2f} | "
          f"z punta {corr(trig, g(zp, 10)):+.2f}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    p, fuente = params_cierre(u)
    robot = u.scene["robot"]
    try:
        nombres = list(robot.joint_names)
    except Exception:
        try:
            nombres = list(robot.data.joint_names)
        except Exception:
            nombres = [str(i) for i in range(robot.data.joint_pos.torch.shape[1])]
    ids = [i for i, nm in enumerate(nombres) if nm.startswith("joint")][:6] or list(range(min(6, len(nombres))))
    print(f"[P] nombres de articulaciones: {nombres}")
    print(f"[P] parametros de la regla de cierre: {p} (fuente: {fuente})")
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[P] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, eje, n, p) for r in range(args_cli.reps)]
        resumen(mm, rs, nombres, ids)
    print("[P] === fin ===")
    env.close()


main()
simulation_app.close()
