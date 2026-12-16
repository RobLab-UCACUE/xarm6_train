"""16-dic: GUARDA estados reales de TRASPASO (politica 1 -> politica 2) para arrancar la politica 2 desde ahi (curriculo inverso).
Mismo rollout determinista y misma regla de traspaso que diagnostico_traspaso.py (original intacto), con los valores decididos el 16-dic:
v punta < 0,001 m/paso (PROVISIONAL), sin condicion de velocidad del tomate (--v_tomate 10).
Por cada episodio con traspaso guarda, en el paso del traspaso: posicion y velocidad de TODAS las articulaciones, posicion del tomate en el
marco del entorno (sin el origen del entorno), velocidad de su centro de masa (6 valores: lineal y angular), z de apoyo, y datos de contexto.
No guarda la orientacion del tomate: es una esfera (hipotesis: no afecta a la fisica); al restaurar se escribira una orientacion neutra.
Solo lectura del simulador (sin Newton, sin entrenar); escribe un archivo .pt en ~/xarm6_lab/estados_traspaso/. Salida con etiqueta [G].
No se ha ejecutado al escribirlo (el entorno del asistente no tiene torch ni Isaac Lab)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=8)
parser.add_argument("--semilla_base", type=int, default=5000)
parser.add_argument("--modelos", nargs="+", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
parser.add_argument("--ventana", type=int, default=10, help="K: pasos seguidos que deben cumplirse")
parser.add_argument("--en_pinza_dxy", type=float, default=0.03)
parser.add_argument("--en_pinza_dz", type=float, default=0.05)
parser.add_argument("--altura", type=float, default=0.08)
parser.add_argument("--v_tomate", type=float, default=10.0)
parser.add_argument("--v_ee", type=float, default=0.001)
parser.add_argument("--placa_var", type=float, default=0.0005)
parser.add_argument("--dedos_var", type=float, default=0.01)
parser.add_argument("--desliz", type=float, default=0.005)
parser.add_argument("--salida", type=str, default=None, help="ruta del .pt; por defecto ~/xarm6_lab/estados_traspaso/traspaso_<corrida>_<modelo>_s<semilla>.pt")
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
from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo, _tensor, _cierre

BASE = os.path.expanduser("~/IsaacLab/logs/rsl_rl/xarm6_pinza3_tomate")
TAREA = "Xarm6-Pinza3-Tomate-v0"
UMBRAL = 0.05  # m: "levantado" de los diagnosticos anteriores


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


def analizar(reg, tm, p):
    """reg: tensores (T, n, ...) ya registrados; tm: paso de terminacion por episodio (-1 = vivo). Devuelve tensores por episodio."""
    T, n = reg["lift"].shape
    K = p.ventana
    dev = reg["lift"].device
    W = T - K + 1
    t_idx = torch.arange(T, device=dev)[:, None]
    vivo_t = (tm[None, :] < 0) | (t_idx < tm[None, :])  # (T, n): el paso t es de este episodio (no de uno reiniciado)
    rel = reg["tp"] - reg["ee"]  # (T, n, 3) tomate - punta
    ee_paso = torch.zeros(T, n, device=dev)
    ee_paso[1:] = torch.linalg.norm(reg["ee"][1:] - reg["ee"][:-1], dim=-1)

    i1 = (reg["cierre"] > 0.5) & (torch.linalg.norm(rel[..., :2], dim=-1) < p.en_pinza_dxy) & (rel[..., 2].abs() < p.en_pinza_dz) & vivo_t
    i2 = (reg["lift"] > p.altura) & vivo_t

    def todo(x):  # bool (T, n) -> (W, n): True si se cumple en los K pasos de la ventana
        return x.unfold(0, K, 1).all(-1)

    def rango(x):  # (T, n) o (T, n, k) -> (W, n): max-min en la ventana (max sobre k si hay k)
        u = x.unfold(0, K, 1)
        r = u.max(-1).values - u.min(-1).values
        return r.max(-1).values if r.dim() == 3 else r

    vt_w = reg["vt"].unfold(0, K, 1).max(-1).values  # (W, n) velocidad maxima del tomate en la ventana
    vee_w = ee_paso.unfold(0, K, 1).max(-1).values  # (W, n) desplazamiento maximo de la punta por paso
    placa_w = rango(reg["placa"])
    dedos_w = rango(reg["dedos"])
    u = rel.unfold(0, K, 1)  # (W, n, 3, K)
    desl_w = torch.linalg.norm(u.max(-1).values - u.min(-1).values, dim=-1)  # (W, n)

    c1, c2 = todo(i1), todo(i2)
    c3 = (vt_w < p.v_tomate) & (vee_w < p.v_ee)
    c4 = (placa_w < p.placa_var) & (dedos_w < p.dedos_var)
    c5 = desl_w < p.desliz
    ok = c1 & c2 & c3 & c4 & c5
    hay = ok.any(0)
    w0 = torch.where(hay, ok.float().argmax(0), torch.zeros(n, dtype=torch.long, device=dev))
    th = w0 + K - 1
    ar = torch.arange(n, device=dev)
    base = c1 & c2  # tomate en la pinza y alto: sobre estas ventanas se mira el mejor valor de cada medida
    inf = torch.full((W, n), float("inf"), device=dev)
    mejor = lambda m: torch.where(base, m, inf).min(0).values
    cerr_alto = ((reg["cierre"] > 0.5) & (reg["lift"] > p.altura) & vivo_t).any(0)  # "solo cerrada y alto"
    return dict(hay=hay, th=torch.where(hay, th, torch.full_like(th, -1)).float(), base=base.any(0), cerr_alto=cerr_alto,
                c1=c1.any(0), c2=c2.any(0), c3=c3.any(0), c4=c4.any(0), c5=c5.any(0),
                e_tilt=reg["tilt"][th, ar], e_alt=reg["lift"][th, ar] * 100.0, e_vt=vt_w[w0, ar], e_vee=vee_w[w0, ar] * 100.0,
                e_placa=placa_w[w0, ar] * 1000.0, e_dedos=dedos_w[w0, ar], e_desl=desl_w[w0, ar] * 100.0,
                m_vt=mejor(vt_w), m_vee=mejor(vee_w) * 100.0, m_placa=mejor(placa_w) * 1000.0, m_dedos=mejor(dedos_w), m_desl=mejor(desl_w) * 100.0)


def rollout(env, u, mlp, T, semilla, eje, n, p):
    robot, tomate = u.scene["robot"], u.scene["object"]
    dev = u.device
    ga = u.cfg.actions.gripper_action
    ids_placa, _ = robot.find_joints([ga.placa_joint])
    ids_dedos, _ = robot.find_joints(list(ga.dedo_joints))
    torch.manual_seed(semilla)
    cfg_r = SceneEntityCfg("robot")
    org = u.scene.env_origins
    J = _tensor(robot.data.joint_pos).shape[1]
    reg = dict(ee=torch.zeros(T, n, 3, device=dev), tp=torch.zeros(T, n, 3, device=dev), vt=torch.zeros(T, n, device=dev),
               placa=torch.zeros(T, n, device=dev), dedos=torch.zeros(T, n, len(ids_dedos), device=dev),
               cierre=torch.zeros(T, n, device=dev), tilt=torch.zeros(T, n, device=dev), lift=torch.zeros(T, n, device=dev),
               jpos=torch.zeros(T, n, J, device=dev), jvel=torch.zeros(T, n, J, device=dev),
               tloc=torch.zeros(T, n, 3, device=dev), tvel=torch.zeros(T, n, 6, device=dev))
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
        z_apoyo = u._z0_tomate.clone() if hasattr(u, "_z0_tomate") else z0.clone()
        banda = z0 > 0.08
        dy = (p0[:, 1] - 0.0035) * 100.0
        ang = torch.rad2deg(torch.atan2(p0[:, 1], p0[:, 0]))
        r0 = torch.linalg.norm(p0, dim=1) * 100.0
        tm = torch.full((n,), -1, dtype=torch.long, device=dev)
        vivo = torch.ones(n, dtype=torch.bool, device=dev)
        for t in range(T):
            obs, rew, term, trunc, _ = env.step(mlp(o))
            o = obs_pol(obs)
            tm = torch.where(vivo & (term | trunc), torch.full_like(tm, t), tm)
            vivo &= ~(term | trunc)
            reg["ee"][t] = _tensor(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]
            tp = tomate.data.root_pos_w.torch
            reg["tp"][t] = tp
            reg["tloc"][t] = tp - org
            reg["lift"][t] = tp[:, 2] - z0
            reg["vt"][t] = torch.linalg.norm(_tensor(tomate.data.root_lin_vel_w)[:, :3], dim=1)
            vel6 = _tensor(tomate.data.root_com_vel_w)
            assert vel6.shape[-1] == 6, f"root_com_vel_w con forma inesperada: {tuple(vel6.shape)}"
            reg["tvel"][t] = vel6
            jp = _tensor(robot.data.joint_pos)
            reg["jpos"][t] = jp
            reg["jvel"][t] = _tensor(robot.data.joint_vel)
            reg["placa"][t] = jp[:, ids_placa[0]]
            reg["dedos"][t] = jp[:, ids_dedos]
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
    res = analizar(reg, tm, p)
    hay = res["hay"]
    th = res["th"].long().clamp_min(0)
    ar = torch.arange(n, device=dev)
    est = dict(joint_pos=reg["jpos"][th, ar], joint_vel=reg["jvel"][th, ar], tomate_pos_local=reg["tloc"][th, ar],
               tomate_vel6=reg["tvel"][th, ar], z_apoyo=z_apoyo, banda=banda, paso=res["th"], dy=dy, ang=ang, r0=r0,
               incl=res["e_tilt"], alt_cm=res["e_alt"])
    est = {k: v[hay] for k, v in est.items()}
    return {k: v.cpu().clone() for k, v in est.items()}, int(hay.sum()), n


def pct(x):
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return "sin datos"
    q = torch.quantile(x.float(), torch.tensor([0.1, 0.5, 0.9]))
    return f"p10 {float(q[0]):.3f} | mediana {float(q[1]):.3f} | p90 {float(q[2]):.3f}"


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    p = args_cli
    if T < p.ventana:
        raise SystemExit("--pasos debe ser >= --ventana")
    if len(args_cli.modelos) != 1:
        raise SystemExit("--modelos: exactamente uno (<corrida>/<model_N.pt>)")
    mm = args_cli.modelos[0]
    ruta = os.path.join(BASE, mm)
    if not os.path.exists(ruta):
        raise SystemExit(f"no existe {ruta}")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    mlp = cargar_mlp(ruta, dev)
    try:
        nombres = list(u.scene["robot"].find_joints(".*")[1])
    except Exception as e:  # no es critico: solo documenta el orden de las articulaciones
        nombres = None
        print(f"[G] aviso: no se obtuvieron los nombres de las articulaciones ({e})")
    partes, hay_tot, n_tot = [], 0, 0
    for r in range(args_cli.reps):
        est, h, nn_ = rollout(env, u, mlp, T, args_cli.semilla_base + r, eje, n, p)
        partes.append(est)
        hay_tot += h
        n_tot += nn_
    d = {k: torch.cat([e[k] for e in partes]) for k in partes[0]}
    d["joint_names"] = nombres
    d["modelo"] = mm
    d["semillas"] = [args_cli.semilla_base + r for r in range(args_cli.reps)]
    d["umbrales"] = dict(ventana=p.ventana, en_pinza_dxy=p.en_pinza_dxy, en_pinza_dz=p.en_pinza_dz, altura=p.altura, v_tomate=p.v_tomate,
                         v_ee=p.v_ee, placa_var=p.placa_var, dedos_var=p.dedos_var, desliz=p.desliz, pasos=T)
    salida = p.salida
    if salida is None:
        salida = os.path.expanduser(f"~/xarm6_lab/estados_traspaso/traspaso_{mm.replace('/', '_').replace('.pt', '')}_s{args_cli.semilla_base}.pt")
    os.makedirs(os.path.dirname(salida), exist_ok=True)
    torch.save(d, salida)
    nest = len(d["paso"])
    print(f"[G] === {mm} | semillas {d['semillas'][0]}..{d['semillas'][-1]} | episodios {n_tot} | con traspaso {hay_tot} | estados guardados {nest} ===")
    print(f"[G] archivo: {salida}")
    print(f"[G] articulaciones (orden): {nombres}")
    print(f"[G] BANDA {int(d['banda'].sum())} | MESA {int((~d['banda']).sum())}")
    print(f"[G] paso del traspaso: {pct(d['paso'])}")
    print(f"[G] altura (cm): {pct(d['alt_cm'])} | incl (deg): {pct(d['incl'])}")
    print(f"[G] tomate local x (m): {pct(d['tomate_pos_local'][:, 0])} | y (m): {pct(d['tomate_pos_local'][:, 1])} | z (m): {pct(d['tomate_pos_local'][:, 2])}")
    print(f"[G] |velocidad de articulacion| max por estado (rad/s): {pct(d['joint_vel'].abs().max(dim=1).values)}")
    print(f"[G] |velocidad lineal del tomate| (m/s): {pct(torch.linalg.norm(d['tomate_vel6'][:, :3], dim=1))} | angular (rad/s): {pct(torch.linalg.norm(d['tomate_vel6'][:, 3:], dim=1))}")
    print(f"[G] joint1 (rad): {pct(d['joint_pos'][:, 0])}")
    print("[G] === fin ===")
    env.close()


main()
simulation_app.close()
