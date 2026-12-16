"""16-dic: mide el TRASPASO (handoff) politica 1 -> politica 2 con la politica actual. Solo lectura (sin Newton, sin entrenar).
Basado en diagnostico_fallos_alturas.py (original intacto): mismo rollout determinista, mismas semillas y mismo registro de posicion inicial.

Condiciones del traspaso (TODAS deben cumplirse durante K pasos seguidos; umbrales PROVISIONALES por argumentos):
  C1 tomate en la pinza: placa cerrada (cierre>0.5) Y tomate cerca de la punta (dxy<en_pinza_dxy, |ez|<en_pinza_dz)
  C2 altura: tomate al menos `altura` m sobre su z inicial
  C3 velocidad casi cero: |v tomate|<v_tomate (m/s) Y desplazamiento de la punta por paso <v_ee (m/paso)
  C4 pinza estable: rango de la placa en la ventana <placa_var (m) Y rango de cada dedo <dedos_var (rad)
  C5 sin deslizamiento: rango (max-min) de la posicion tomate-punta en la ventana <desliz (m)
Un episodio sin ventana que cumpla todo = el timeout de seguridad lo cortaria (no hay traspaso).
NO se dispara con "pinza cerrada" sola: se imprime cuantos episodios tendrian cerrada+altura pero no traspaso.
Los umbrales son una propuesta para medir, no una decision: la salida muestra la distribucion de cada medida para elegirlos.
Salida con etiqueta [H]. No se ha ejecutado al escribirlo (el entorno del asistente no tiene torch ni Isaac Lab)."""
import argparse, os
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--pasos", type=int, default=240)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--semilla_base", type=int, default=3000)
parser.add_argument("--modelos", nargs="+", required=True, help="<corrida>/<model_N.pt> relativo a la carpeta de logs")
parser.add_argument("--ventana", type=int, default=10, help="K: pasos seguidos que deben cumplirse")
parser.add_argument("--en_pinza_dxy", type=float, default=0.03)
parser.add_argument("--en_pinza_dz", type=float, default=0.05)
parser.add_argument("--altura", type=float, default=0.08)
parser.add_argument("--v_tomate", type=float, default=0.03)
parser.add_argument("--v_ee", type=float, default=0.003)
parser.add_argument("--placa_var", type=float, default=0.0005)
parser.add_argument("--dedos_var", type=float, default=0.01)
parser.add_argument("--desliz", type=float, default=0.005)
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
    reg = dict(ee=torch.zeros(T, n, 3, device=dev), tp=torch.zeros(T, n, 3, device=dev), vt=torch.zeros(T, n, device=dev),
               placa=torch.zeros(T, n, device=dev), dedos=torch.zeros(T, n, len(ids_dedos), device=dev),
               cierre=torch.zeros(T, n, device=dev), tilt=torch.zeros(T, n, device=dev), lift=torch.zeros(T, n, device=dev))
    with torch.inference_mode():
        obs, _ = env.reset()
        o = obs_pol(obs)
        p0 = tomate.data.root_pos_w.torch[:, :2] - robot.data.root_pos_w.torch[:, :2]
        z0 = tomate.data.root_pos_w.torch[:, 2].clone()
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
            reg["lift"][t] = tp[:, 2] - z0
            reg["vt"][t] = torch.linalg.norm(_tensor(tomate.data.root_lin_vel_w)[:, :3], dim=1)
            jp = _tensor(robot.data.joint_pos)
            reg["placa"][t] = jp[:, ids_placa[0]]
            reg["dedos"][t] = jp[:, ids_dedos]
            reg["cierre"][t] = _cierre(u, cfg_r)
            reg["tilt"][t] = torch.rad2deg(torch.acos(pinza_hacia_abajo(u, eje_local=eje, potencia=1.0).clamp(0.0, 1.0)))
    res = analizar(reg, tm, p)
    res.update(dy=dy, ang=ang, r0=r0, banda=banda, vivo=vivo, lev=reg["lift"][-1] > UMBRAL)
    return {k: v.cpu() for k, v in res.items()}


def pct(x):
    x = x[torch.isfinite(x)]
    if x.numel() == 0:
        return "sin datos"
    q = torch.quantile(x.float(), torch.tensor([0.1, 0.5, 0.9]))
    return f"p10 {float(q[0]):.3f} | mediana {float(q[1]):.3f} | p90 {float(q[2]):.3f}"


def resumen(nombre, rs, p):
    d = {k: torch.cat([r[k] for r in rs]) for k in rs[0]}
    n, v = len(d["hay"]), d["vivo"]
    print(f"[H] === {nombre} | {n} episodios | vivos {int(v.sum())} | ventana K={p.ventana} pasos ===")
    print(f"[H] umbrales (PROVISIONALES): en pinza dxy<{p.en_pinza_dxy} m, |ez|<{p.en_pinza_dz} m | altura>{p.altura} m | v tomate<{p.v_tomate} m/s, v punta<{p.v_ee} m/paso | placa<{p.placa_var} m, dedos<{p.dedos_var} rad | desliz<{p.desliz} m")
    print(f"[H] levantados al final {int((v & d['lev']).sum())} | cerrada+alto alguna vez {int(d['cerr_alto'].sum())} | TRASPASO cumplido {int(d['hay'].sum())} | sin traspaso {int((~d['hay']).sum())}")
    for nom_s, ms in (("BANDA", d["banda"]), ("MESA", ~d["banda"])):
        print(f"[H] {nom_s}: episodios {int(ms.sum())} | levantados {int((v & d['lev'] & ms).sum())} | cerrada+alto {int((d['cerr_alto'] & ms).sum())} | traspaso {int((d['hay'] & ms).sum())}")
    print(f"[H] alguna ventana cumple (de {n}): C1 en pinza {int(d['c1'].sum())} | C2 altura {int(d['c2'].sum())} | C3 quieto {int(d['c3'].sum())} | C4 pinza estable {int(d['c4'].sum())} | C5 sin deslizar {int(d['c5'].sum())} | C1+C2 a la vez {int(d['base'].sum())}")
    h = d["hay"]
    print(f"[H] paso del traspaso (0-{p.pasos - 1}): {pct(d['th'][h])}")
    print(f"[H] en el traspaso: incl (deg) {pct(d['e_tilt'][h])}")
    print(f"[H] en el traspaso: altura (cm) {pct(d['e_alt'][h])}")
    print(f"[H] en el traspaso: v tomate max (m/s) {pct(d['e_vt'][h])}")
    print(f"[H] en el traspaso: v punta max (cm/paso) {pct(d['e_vee'][h])}")
    print(f"[H] en el traspaso: rango placa (mm) {pct(d['e_placa'][h])}")
    print(f"[H] en el traspaso: rango dedos (rad) {pct(d['e_dedos'][h])}")
    print(f"[H] en el traspaso: deslizamiento (cm) {pct(d['e_desl'][h])}")
    b = d["base"]
    print(f"[H] MEJOR valor por episodio con C1+C2 ({int(b.sum())} ep.), para elegir umbrales:")
    print(f"[H]   v tomate max (m/s) {pct(d['m_vt'][b])}")
    print(f"[H]   v punta max (cm/paso) {pct(d['m_vee'][b])}")
    print(f"[H]   rango placa (mm) {pct(d['m_placa'][b])}")
    print(f"[H]   rango dedos (rad) {pct(d['m_dedos'][b])}")
    print(f"[H]   deslizamiento (cm) {pct(d['m_desl'][b])}")
    ids = torch.nonzero(v & d["lev"] & ~d["hay"]).flatten()
    print(f"[H] LEVANTADOS SIN traspaso ({len(ids)}; se listan hasta 30): sup | dy | ang | r0 | C1 C2 C3 C4 C5 (1 = alguna ventana lo cumple)")
    for i in ids.tolist()[:30]:
        fl = "".join(("1" if bool(d[k][i]) else "0") for k in ("c1", "c2", "c3", "c4", "c5"))
        print(f"[H]   {'B' if bool(d['banda'][i]) else 'M'} | {float(d['dy'][i]):+.1f} | {float(d['ang'][i]):+.0f} | {float(d['r0'][i]):.1f} | {fl}")


def main():
    n, T = args_cli.num_envs, args_cli.pasos
    p = args_cli
    if T < p.ventana:
        raise SystemExit("--pasos debe ser >= --ventana")
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=n)
    env = gym.make(TAREA, cfg=cfg)
    u = env.unwrapped
    dev = u.device
    eje = tuple(u.cfg.rewards.pinza_vertical.params["eje_local"])
    for mm in args_cli.modelos:
        ruta = os.path.join(BASE, mm)
        if not os.path.exists(ruta):
            print(f"[H] {mm}: no existe, se omite")
            continue
        mlp = cargar_mlp(ruta, dev)
        rs = [rollout(env, u, mlp, T, args_cli.semilla_base + r, eje, n, p) for r in range(args_cli.reps)]
        resumen(mm, rs, p)
    print("[H] === fin ===")
    env.close()


main()
simulation_app.close()
