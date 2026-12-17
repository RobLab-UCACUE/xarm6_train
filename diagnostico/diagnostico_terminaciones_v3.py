"""17-dic: diagnostico de TERMINACIONES (solo lectura, sin Newton, sin entrenar). Salida con etiqueta [T].
Para cada episodio que termina antes de tiempo registra: causa (tomate_cayo / joint4_giro / otra terminacion / time_out),
paso, zona (mesa o escalon), altura del escalon propio y de sus vecinos en y, y el estado UN PASO ANTES de terminar
(tras terminar, el entorno se reinicia solo y las posiciones ya serian de otro episodio).
Usa env.unwrapped.termination_manager.get_term(nombre) (verificado en termination_manager.py:184) y, de la escalera,
env._escalon_tomate (-1 = mesa) y env._h_escalon (num_envs, 3) (los escribe escalera_pinza3.py en cada reinicio).
v3 (17-dic): ademas guarda la altura de la punta sobre el CENTRO del tomate tras 1 paso (ee0, cm; >0 = punta por encima) y la reparte por grupos.
v2 (17-dic): ademas registra el PRIMER paso en que el tomate se aleja >1 cm de donde nacio, con la distancia punta-tomate, la altura de la punta sobre el reposo del tomate y la velocidad de la punta en ese instante (para saber si la pinza lo empuja o si lo mueve otra cosa).
Semilla base 3000 por defecto, igual que fallos_alturas y traspaso."""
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
from xarm6_tasks.registro import registrar
registrar()
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
from xarm6_tasks.recompensas_pinza3 import _tensor

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
NOMC = ("tomate_cayo", "joint4_giro", "otra_terminacion", "time_out")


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
    robot, tomate = u.scene["robot"], u.scene["object"]
    tmg = u.termination_manager
    dev = u.device
    ar = torch.arange(n, device=dev)
    torch.manual_seed(semilla)
    c_cayo = torch.zeros(n, dtype=torch.long, device=dev)
    c_j4 = torch.ones(n, dtype=torch.long, device=dev)
    c_otra = torch.full((n,), 2, dtype=torch.long, device=dev)
    c_to = torch.full((n,), 3, dtype=torch.long, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        base = robot.data.root_pos_w.torch[:, :2].clone()
        p0 = tomate.data.root_pos_w.torch[:, :2] - base
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        ang = torch.rad2deg(torch.atan2(p0[:, 1], p0[:, 0]))
        r0 = torch.linalg.norm(p0, dim=1) * 100.0
        esc = getattr(u, "_escalon_tomate", None)
        esc = torch.full((n,), -1, dtype=torch.long, device=dev) if esc is None else esc.clone().long()
        hs = getattr(u, "_h_escalon", None)
        hs = torch.zeros(n, 3, device=dev) if hs is None else hs.clone()
        zero = torch.zeros(n, device=dev)
        hp = torch.where(esc >= 0, hs.gather(1, esc.clamp_min(0).unsqueeze(1)).squeeze(1), zero)
        hv_m = torch.where(esc >= 1, hs.gather(1, (esc - 1).clamp_min(0).unsqueeze(1)).squeeze(1), zero)
        hv_p = torch.where((esc >= 0) & (esc <= 1), hs.gather(1, (esc + 1).clamp(0, 2).unsqueeze(1)).squeeze(1), zero)
        causa = torch.full((n,), -1, dtype=torch.long, device=dev)
        tm = torch.full((n,), -1, dtype=torch.long, device=dev)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        g = {k: torch.zeros(n, device=dev) for k in ("dz", "dist", "desp", "ez", "amb")}
        mov_t = torch.full((n,), -1, dtype=torch.long, device=dev)
        ee0 = torch.zeros(n, device=dev)
        m = {k: torch.zeros(n, device=dev) for k in ("dist", "zp", "vee")}
        ee_prev = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :].clone()
        for t in range(T):
            ee = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            tp = tomate.data.root_pos_w.torch
            pre = {"dz": (tp[:, 2] - z0) * 100.0,
                   "dist": torch.linalg.norm(tp - ee, dim=1) * 100.0,
                   "desp": torch.linalg.norm(tp[:, :2] - base - p0, dim=1) * 100.0,
                   "ez": (tp[:, 2] - ee[:, 2]) * 100.0}
            if t == 1:
                ee0 = (ee[:, 2] - z0) * 100.0
            vee = torch.linalg.norm(ee - ee_prev, dim=1) * 100.0
            nuevo_mov = vivo & (mov_t < 0) & (pre["desp"] > 1.0)
            mov_t = torch.where(nuevo_mov, torch.full_like(mov_t, max(t - 1, 0)), mov_t)
            m["dist"] = torch.where(nuevo_mov, pre["dist"], m["dist"])
            m["zp"] = torch.where(nuevo_mov, (ee[:, 2] - z0) * 100.0, m["zp"])
            m["vee"] = torch.where(nuevo_mov, vee, m["vee"])
            ee_prev = ee.clone()
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            cay = tmg.get_term("object_dropping").bool()
            j4 = tmg.get_term("joint4_giro").bool()
            nuevo = vivo & (term | trunc)
            c = torch.where(cay, c_cayo, torch.where(j4, c_j4, torch.where(term, c_otra, c_to)))
            causa = torch.where(nuevo, c, causa)
            tm = torch.where(nuevo, torch.full_like(tm, t), tm)
            for k in ("dz", "dist", "desp", "ez"):
                g[k] = torch.where(nuevo, pre[k], g[k])
            g["amb"] = torch.where(nuevo, (cay & j4).float(), g["amb"])
            vivo &= ~(term | trunc)
    res = dict(dy=dy, ang=ang, r0=r0, esc=esc, hp=hp, hv_m=hv_m, hv_p=hv_p, causa=causa, tm=tm,
               dz=g["dz"], dist=g["dist"], desp=g["desp"], ez=g["ez"], amb=g["amb"],
               mov_t=mov_t, mov_dist=m["dist"], mov_zp=m["zp"], mov_vee=m["vee"], ee0=ee0)
    return {k: v.cpu() for k, v in res.items()}


def resumen(nombre, rs):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    n = len(d["tm"])
    fin = d["tm"] >= 0
    esc = d["esc"]
    en_esc = esc >= 0
    print(f"[T] === {nombre} | episodios {n} | terminaron antes de tiempo {int(fin.sum())} ===")
    for nom_z, mz in (("ESCALON", en_esc), ("MESA", ~en_esc)):
        partes = " | ".join(f"{NOMC[k]} {int((fin & mz & (d['causa'] == k)).sum())}" for k in range(4))
        print(f"[T] {nom_z}: episodios {int(mz.sum())} | {partes} | cayo y joint4 a la vez {int((fin & mz & (d['amb'] > 0.5)).sum())}")
    for i in range(3):
        m = esc == i
        if bool(m.any()):
            print(f"[T] escalon {i}: episodios {int(m.sum())} | terminaron {int((fin & m).sum())} | altura media {float(d['hp'][m].mean()) * 100:.1f} cm")
    cortes = (0.06, 0.13, 0.20, 0.271)
    for a, b in zip(cortes[:-1], cortes[1:]):
        m = en_esc & (d["hp"] >= a) & (d["hp"] < b)
        print(f"[T] escalon de {a * 100:.0f} a {b * 100:.0f} cm: episodios {int(m.sum())} | terminaron {int((fin & m).sum())}")
    alto = en_esc & (torch.maximum(d["hv_m"], d["hv_p"]) > d["hp"] + 0.01)
    for nom, m in (("con vecino en y MAS ALTO (>1 cm)", alto), ("sin vecino en y mas alto", en_esc & ~alto)):
        print(f"[T] escalon {nom}: episodios {int(m.sum())} | terminaron {int((fin & m).sum())}")
    mv = d["mov_t"] >= 0
    for nom_z, mz in (("ESCALON", en_esc), ("MESA", ~en_esc)):
        mm_ = mz & mv
        cerca = mm_ & (d["mov_dist"] < 8.0)
        print(f"[T] {nom_z}: el tomate se aleja >1 cm en {int(mm_.sum())} de {int(mz.sum())} episodios | con la punta a <8 cm en ese paso {int(cerca.sum())} | con la punta a >=8 cm {int((mm_ & ~cerca).sum())} | de los que terminaron: {int((fin & mm_).sum())} de {int((fin & mz).sum())}")
    q = torch.tensor([0.1, 0.5, 0.9])
    for nom, mz in (("ESCALON que terminaron", en_esc & fin), ("ESCALON que NO terminaron", en_esc & ~fin), ("MESA", ~en_esc)):
        if bool(mz.any()):
            p = torch.quantile(d["ee0"][mz], q)
            print(f"[T] altura de la punta sobre el centro del tomate tras 1 paso (cm), {nom} ({int(mz.sum())}): p10 {float(p[0]):+.1f} | mediana {float(p[1]):+.1f} | p90 {float(p[2]):+.1f}")
    for a, b in ((-99.0, -2.0), (-2.0, 3.0), (3.0, 8.0), (8.0, 99.0)):
        mz = en_esc & (d["ee0"] >= a) & (d["ee0"] < b)
        print(f"[T] ESCALON con la punta de {a:+.0f} a {b:+.0f} cm del centro del tomate al inicio: episodios {int(mz.sum())} | terminaron {int((fin & mz).sum())}")
    ids = torch.nonzero(fin).flatten()
    ids = ids[torch.argsort(d["tm"][ids])]
    print("[T] POR EPISODIO que termino (por paso): zona | escalon | h propia (cm) | h vecino -y | h vecino +y | dy | ang | r0 | paso | causa | tomate dz antes (cm) | punta-tomate antes (cm) | tomate desplazado antes (cm) | ez antes (cm) | 1er movimiento: paso | punta-tomate (cm) | punta sobre reposo (cm) | v punta (cm/paso) | punta inicial sobre centro (cm)")
    for i in ids.tolist():
        print(f"[T]   {'E' if bool(en_esc[i]) else 'M'} | {int(esc[i])} | {float(d['hp'][i]) * 100:.1f} | {float(d['hv_m'][i]) * 100:.1f} | {float(d['hv_p'][i]) * 100:.1f}"
              f" | {float(d['dy'][i]):+.1f} | {float(d['ang'][i]):+.0f} | {float(d['r0'][i]):.1f} | {int(d['tm'][i])} | {NOMC[int(d['causa'][i])]}"
              f" | {float(d['dz'][i]):+.2f} | {float(d['dist'][i]):.1f} | {float(d['desp'][i]):.2f} | {float(d['ez'][i]):+.2f}"
              f" | {int(d['mov_t'][i])} | {float(d['mov_dist'][i]):.1f} | {float(d['mov_zp'][i]):+.1f} | {float(d['mov_vee'][i]):.2f} | {float(d['ee0'][i]):+.1f}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[T] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, args_cli.semilla_base + r, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[T] === fin ===")
    env.close()


main()
simulation_app.close()
