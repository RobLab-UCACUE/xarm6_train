"""8-dic [W]: recoge datos para imitar la guia de q1 (opcion A, tipo DAgger). Corre la politica CON la guia puesta (solo antes del
primer agarre) y guarda, por paso: obs (la que ve la politica), a0_pol (acion de q1 de la politica), a0_lab = a0_pol + guia
(etiqueta), antes (True mientras no haya agarrado). No modifica cfg ni checkpoints. Semillas 2000+ (distintas de las de evaluacion)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=5)
parser.add_argument("--g", type=float, default=1.0)
parser.add_argument("--lado", type=str, default="ambos", choices=["ambos", "neg"])
parser.add_argument("--semilla0", type=int, default=2000)
parser.add_argument("--modelo", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
parser.add_argument("--out", required=True, help="nombre del archivo de salida (se guarda en ~/xarm6_lab/imitacion; no se sobrescribe)")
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


def rollout(env, u, mlp, semilla, n, T):
    robot, ee, tomate = u.scene["robot"], u.scene["ee_frame"], u.scene["object"]
    dev = u.device
    cfg_r, cfg_o, cfg_e = SceneEntityCfg("robot"), SceneEntityCfg("object"), SceneEntityCfg("ee_frame")
    torch.manual_seed(semilla)
    O, AP, AL, AN = [], [], [], []
    cierre = torch.zeros(T, n, device=dev)
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        ya = torch.zeros(n, dtype=torch.bool, device=dev)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            a = mlp(o).clone()
            a0p = a[:, 0].clone()
            root = _tensor(robot.data.root_pos_w)[:, :2]
            tip = _tensor(ee.data.target_pos_w)[..., 0, :2] - root
            tom = _tensor(tomate.data.root_pos_w)[:, :2] - root
            err = torch.atan2(tom[:, 1], tom[:, 0]) - torch.atan2(tip[:, 1], tip[:, 0])
            ag = torch.clamp(err / 0.05, min=-1.0, max=1.0)
            if args_cli.lado == "neg":
                ag = torch.clamp(ag, max=0.0)
            antes = ~ya
            guia = args_cli.g * ag * antes.float()
            O.append(o.clone().cpu()); AP.append(a0p.cpu()); AL.append((a0p + guia).cpu()); AN.append(antes.cpu())
            a[:, 0] += guia
            obs, rew, term, trunc, _ = env.step(a)
            o = obs_pol(obs)
            vivo &= ~(term | trunc)
            cierre[t] = _cierre(u, cfg_r)
            ya = ya | ((_dist_ee_tomate(u, cfg_o, cfg_e) < 0.04) & (cierre[t] > 0.5))
            ya = torch.where(term | trunc, torch.zeros_like(ya), ya)
    hay = (cierre > 0.5).any(0)
    return (torch.stack(O).reshape(T * n, -1), torch.stack(AP).reshape(-1), torch.stack(AL).reshape(-1),
            torch.stack(AN).reshape(-1), int((hay & vivo).sum().cpu()), int(vivo.sum().cpu()))


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    dst = os.path.join(os.path.expanduser("~/xarm6_lab/imitacion"), args_cli.out)
    if os.path.exists(dst):
        raise SystemExit("Ya existe (no se sobrescribe): " + dst)
    ruta = os.path.join(BASE, args_cli.modelo)
    if not os.path.exists(ruta):
        raise SystemExit("No existe: " + ruta)
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    mlp = cargar_mlp(ruta, u.device)
    rs = [rollout(env, u, mlp, args_cli.semilla0 + r, n, T) for r in range(args_cli.reps)]
    obs = torch.cat([r[0] for r in rs]); ap = torch.cat([r[1] for r in rs]); al = torch.cat([r[2] for r in rs]); an = torch.cat([r[3] for r in rs])
    cierran, vivos = sum(r[4] for r in rs), sum(r[5] for r in rs)
    torch.save(dict(obs=obs, a0_pol=ap, a0_lab=al, antes=an, modelo=args_cli.modelo, g=args_cli.g, lado=args_cli.lado), dst)
    d = (al - ap)[an]
    print(f"[W] modelo {args_cli.modelo} | guia {args_cli.lado} g={args_cli.g} | semillas {args_cli.semilla0}..{args_cli.semilla0 + args_cli.reps - 1}")
    print(f"[W] muestras {obs.shape[0]} (obs dim {obs.shape[1]}) | antes del agarre {int(an.sum())} ({100.0 * float(an.float().mean()):.1f} %)")
    print(f"[W] guia antes del agarre (unidades de accion): media {float(d.mean()):+.3f} | |media| {float(d.abs().mean()):.3f} | min {float(d.min()):+.2f} | max {float(d.max()):+.2f}")
    print(f"[W] a0_pol antes del agarre: media {float(ap[an].mean()):+.3f} sd {float(ap[an].std()):.3f} | a0_lab: media {float(al[an].mean()):+.3f} sd {float(al[an].std()):.3f}")
    print(f"[W] comprobacion: cierran {cierran}/{vivos} episodios (con guia deberia ser ~100 %)")
    print("[W] guardado:", dst)
    env.close()


main()
simulation_app.close()
