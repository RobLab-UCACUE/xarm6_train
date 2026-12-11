"""27-nov: predicen j5/inclinacion/ex/dist en el paso 20 que el episodio levante? Sin Newton, sin entrenar."""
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
from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo, _tensor, _cierre, _dist_ee_tomate

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
NOM = (0.5045, 0.0035)
UMBRAL = 0.05
P = 20
# columnas de S: 0 dist, 1 ey, 2 ex, 3 ez, 4 incl, 5 a_pinza, 6 cierre, 7 j5, 8 q1, 9 alt
VARS = ((0, "dist"), (1, "ey"), (2, "ex"), (4, "incl"), (7, "j5"))
BINS = (("j5", 7, (-1e9, 0.0, 5.0, 10.0, 15.0, 1e9)),
        ("incl", 4, (-1e9, 12.0, 15.0, 18.0, 21.0, 1e9)),
        ("dist", 0, (0.0, 2.5, 3.5, 4.5, 6.0, 1e9)))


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
    torch.manual_seed(semilla)
    cfg_o, cfg_e, cfg_r = SceneEntityCfg("object"), SceneEntityCfg("ee_frame"), SceneEntityCfg("robot")
    reg = {k: torch.zeros(T, n, device=dev) for k in ("ex", "ey", "ez", "dist", "cierre", "lift", "q1", "tilt", "ap")}
    jq = torch.zeros(T, n, 6, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        dy = (p0[:, 1] - NOM[1]) * 100.0
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            ee = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            tp = tomate.data.root_pos_w.torch
            reg["ex"][t] = (tp[:, 0] - ee[:, 0]) * 100.0
            reg["ey"][t] = (tp[:, 1] - ee[:, 1]) * 100.0
            reg["ez"][t] = (tp[:, 2] - ee[:, 2]) * 100.0
            reg["dist"][t] = _dist_ee_tomate(u, cfg_o, cfg_e)
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["lift"][t] = tp[:, 2] - z0
            reg["q1"][t] = torch.rad2deg(robot.data.joint_pos.torch[:, idx[0]])
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
            reg["ap"][t] = _tensor(u.action_manager.action)[:, 6]
            jq[t] = torch.rad2deg(robot.data.joint_pos.torch[:, idx])
    S = torch.stack([reg["dist"] * 100.0, reg["ey"], reg["ex"], reg["ez"], reg["tilt"], reg["ap"],
                     reg["cierre"], jq[:, :, 4], reg["q1"], reg["lift"] * 100.0], dim=2)
    res = dict(dy=dy, vivo=vivo, lev=reg["lift"][-1] > UMBRAL)
    out = {k: v.cpu() for k, v in res.items()}
    out["S"] = S.cpu()
    return out


def subconjunto(nombre, s, y, mk):
    n = int(mk.sum())
    k_lev = int(y[mk].sum())
    print(f"[J] -- {nombre}: vivos {n}, levantados {k_lev}")
    if n < 8 or k_lev == 0 or k_lev == n:
        print("[J]    sin variacion suficiente (n < 8, o todos o ninguno levantados); no se calcula")
        return
    for k, nom in VARS:
        x = s[mk, k]
        c = torch.corrcoef(torch.stack([x, y[mk]]))[0, 1]
        print(f"[J]    corr(paso {P} {nom}, levantado) = {float(c):+.2f}")
    for nom, k, cortes in BINS:
        x = s[:, k]
        txt = []
        for a, b in zip(cortes[:-1], cortes[1:]):
            m2 = mk & (x >= a) & (x < b)
            txt.append(f"[{a:g},{b:g}): {int(y[m2].sum())}/{int(m2.sum())}")
        print(f"[J]    levantados por intervalo de {nom} (paso {P}): " + " | ".join(txt))


def resumen(nombre, rs):
    S = torch.cat([r["S"] for r in rs], dim=1)
    dy = torch.cat([r["dy"] for r in rs])
    v = torch.cat([r["vivo"] for r in rs])
    lev = torch.cat([r["lev"] for r in rs])
    s = S[P - 1]
    y = lev.float()
    print(f"[J] === {nombre} | vivos {int(v.sum())}/{len(v)} ===")
    print("[J] unidades: dist cm; ey, ex cm (tomate - pinza); incl, j5 grados; intervalos [a,b) con levantados/total")
    subconjunto("todos los vivos", s, y, v)
    subconjunto("dy > 3 cm", s, y, v & (dy >= 3.0))
    subconjunto("dy -1.5..3 cm", s, y, v & (dy >= -1.5) & (dy < 3.0))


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
            print(f"[J] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, 1000 + r, idx, eje, n) for r in range(args_cli.reps)]
        resumen(mm, rs)
    print("[J] === fin ===")
    env.close()


main()
simulation_app.close()
