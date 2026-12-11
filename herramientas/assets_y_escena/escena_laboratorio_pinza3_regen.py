"""Escena del laboratorio (Setup.step): xArm6 + pinza v2, bloque y franjas, banda QUIETA, 3 bandejas y 7 tomates (esferas)."""
import argparse
import math
import os
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Escena laboratorio: banda quieta")
parser.add_argument("--altura", type=float, default=0.165, help="z de la base del robot sobre la mesa (m, medida del usuario)")
parser.add_argument("--masa", type=float, default=0.15, help="masa de cada tomate (kg, provisional)")
parser.add_argument("--diametro", type=float, default=0.07, help="diametro del tomate (m; CAD 69x70x67 mm)")
parser.add_argument("--pasos", type=int, default=300, help="pasos de fisica")
parser.add_argument("--ganancia", type=float, default=22.79, help="rad de dedo por m de placa")
parser.add_argument("--pausa", type=float, default=0.0, help="segundos de espera por paso (ver mas lento)")
parser.add_argument("--alcance", action="store_true", help="recorre la pose de reposo y las poses de agarre de los 7 tomates (pinza abierta)")
parser.add_argument("--cinematica", type=str, default="~/xarm6_lab/herramientas/assets_y_escena/cinematica_pinza3.json", help="JSON de calibrar_cinematica_pinza3.py")
parser.add_argument("--amort_tomate", type=float, default=8.0, help="amortiguamiento angular de los tomates (frena la rodadura)")
parser.add_argument("--agarre", action="store_true", help="agarra un tomate de la banda, lo lleva a una bandeja y lo suelta")
parser.add_argument("--tomate", type=int, default=0, help="indice del tomate de la banda (0..3) para --agarre")
parser.add_argument("--secuencia", action="store_true", help="agarra los 4 tomates de la banda, uno tras otro, y los reparte en las bandejas")
parser.add_argument("--esperar", action="store_true", help="deja la ventana abierta al final (Ctrl+C para salir)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
simulation_app = AppLauncher(args_cli).app

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.sim import SimulationContext

USD = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2_regen.usd")
ROBOT_CFG = ArticulationCfg(
    prim_path="/World/Robot",
    articulation_root_prim_path="/root_joint",
    spawn=sim_utils.UsdFileCfg(usd_path=USD),
    actuators={
        "brazo_placa": ImplicitActuatorCfg(joint_names_expr=["joint.*", "placa_joint"], stiffness=None, damping=None),
        "dedos": ImplicitActuatorCfg(joint_names_expr=["dedo.*_joint"], stiffness=5.0, damping=0.1, effort_limit_sim=0.25),
    },
)

# --- Medidas del Setup.step (mm del CAD -> m del simulador). CAD (x, y_arriba, z) -> sim (x, -z, y - 100 mm); y_CAD = 100 es la mesa.
H_MESA = 0.020          # tablero CAD: y 80..100
MESA = (1.4, 1.4, H_MESA)
MESA_CENTRO = (0.1, 0.0)   # CAD x -600..800, z -700..700
BLOQUE = (0.198, 0.141)    # medidas del usuario; 19,8 cm a lo largo de x (confirmado por el CAD)
FRANJA_ALTO, FRANJA_LARGO = 0.025, 0.6275
BANDA_X, BANDA_Y = (0.252, 0.728), (-0.540, 0.548)   # CAD z -548..540 -> y = -z
BANDA_Z = 0.087            # superficie de la banda (los tomates del CAD empiezan en y_CAD = 187)
BANDEJA_X, BANDEJA_Y = -0.375, (0.30, 0.0, -0.30)    # 250x250x30 mm; centros CAD z = -300, 0, 300
BANDEJA_T, BANDEJA_ALTO, BANDEJA_FONDO = 0.004, 0.030, 0.007   # espesor de pared: SUPUESTO; fondo 7 mm: del CAD (tomates en y_CAD = 107)
GRIS, NEGRO = (0.55, 0.55, 0.58), (0.1, 0.1, 0.1)
ROJO, AMARILLO, VERDE, MARRON = (0.85, 0.1, 0.1), (0.95, 0.8, 0.1), (0.5, 0.8, 0.15), (0.5, 0.35, 0.2)
# (x, y, sobre, color): centros de las cajas del CAD; colores y bandeja de cada uno: SUPUESTOS a partir de la captura
TOMATES = [
    (0.5045, 0.0035, "banda", ROJO), (0.6045, 0.1035, "banda", ROJO),
    (0.4795, 0.2035, "banda", VERDE), (0.4295, 0.3785, "banda", MARRON),
    (-0.3755, 0.0035, "bandeja", AMARILLO), (-0.3855, 0.3035, "bandeja", ROJO), (-0.3705, -0.2965, "bandeja", VERDE),
]


def caja_fija(ruta, tam, pos, color):
    cfg = sim_utils.CuboidCfg(
        size=tam,
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
    )
    cfg.func(ruta, cfg, translation=pos)


def rotar(q, v):
    t = 2.0 * torch.linalg.cross(q[:3], v)
    return v + q[3] * t + torch.linalg.cross(q[:3], t)


def main():
    H = args_cli.altura
    R = args_cli.diametro / 2
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    suelo = sim_utils.GroundPlaneCfg()
    suelo.func("/World/defaultGroundPlane", suelo, translation=(0.0, 0.0, -0.9))
    luz = sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    luz.func("/World/Light", luz)

    caja_fija("/World/Mesa", MESA, (MESA_CENTRO[0], MESA_CENTRO[1], -H_MESA / 2), (0.85, 0.78, 0.65))
    # patas (SUPUESTAS: 5x5 cm en las esquinas del tablero; la mesa real mide 90 cm de alto)
    for i, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        caja_fija(f"/World/Pata{i}", (0.05, 0.05, 0.9 - H_MESA),
                  (MESA_CENTRO[0] + sx * 0.65, sy * 0.65, -H_MESA - (0.9 - H_MESA) / 2), (0.3, 0.3, 0.3))
    caja_fija("/World/Bloque", (*BLOQUE, H), (0.0, 0.0, H / 2), NEGRO)
    for i, s in enumerate((1, -1)):
        caja_fija(f"/World/Franja{i}", (BLOQUE[0], FRANJA_LARGO, FRANJA_ALTO),
                  (0.0, s * (BLOQUE[1] / 2 + FRANJA_LARGO / 2), FRANJA_ALTO / 2), NEGRO)
    bx, by = 0.5 * (BANDA_X[0] + BANDA_X[1]), 0.5 * (BANDA_Y[0] + BANDA_Y[1])
    caja_fija("/World/Banda", (BANDA_X[1] - BANDA_X[0], BANDA_Y[1] - BANDA_Y[0], BANDA_Z), (bx, by, BANDA_Z / 2), (0.3, 0.3, 0.32))
    for i, cy in enumerate(BANDEJA_Y):
        caja_fija(f"/World/Bandeja{i}_fondo", (0.25, 0.25, BANDEJA_FONDO), (BANDEJA_X, cy, BANDEJA_FONDO / 2), GRIS)
        zp = BANDEJA_ALTO / 2
        for j, s in enumerate((1, -1)):
            caja_fija(f"/World/Bandeja{i}_pared_y{j}", (0.25, BANDEJA_T, BANDEJA_ALTO), (BANDEJA_X, cy + s * (0.125 - BANDEJA_T / 2), zp), GRIS)
            caja_fija(f"/World/Bandeja{i}_pared_x{j}", (BANDEJA_T, 0.25 - 2 * BANDEJA_T, BANDEJA_ALTO), (BANDEJA_X + s * (0.125 - BANDEJA_T / 2), cy, zp), GRIS)

    ROBOT_CFG.init_state.pos = (0.0, 0.0, H)
    print("[L] init_state.joint_pos original:", ROBOT_CFG.init_state.joint_pos)
    ROBOT_CFG.init_state.joint_pos = {**{k: v for k, v in ROBOT_CFG.init_state.joint_pos.items() if k != ".*"}, "joint2": -0.505901, "joint3": -0.385387, "joint5": 0.891288}
    robot = Articulation(cfg=ROBOT_CFG)
    tomates = []
    for i, (x, y, donde, color) in enumerate(TOMATES):
        z = (BANDA_Z if donde == "banda" else BANDEJA_FONDO) + R + 0.002
        tomates.append(RigidObject(cfg=RigidObjectCfg(
            prim_path=f"/World/Tomate{i}",
            spawn=sim_utils.SphereCfg(
                radius=R,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(angular_damping=args_cli.amort_tomate),
                mass_props=sim_utils.MassPropertiesCfg(mass=args_cli.masa),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(x, y, z)),
        )))
    sim.reset()

    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    bx_ = {n: i for i, n in enumerate(robot.data.body_names)}
    pid = jx["placa_joint"]
    fid = [jx[f"dedo{i}_joint"] for i in (1, 2, 3)]
    idedo = [bx_[f"dedo{i}"] for i in (1, 2, 3)]
    lim = robot.data.joint_pos_limits.torch[0].cpu()
    th_min, th_max = float(lim[fid[0]][0]), float(lim[fid[0]][1])
    q0 = robot.data.default_joint_pos.torch.clone()
    robot.write_joint_state_to_sim_index(position=q0, velocity=torch.zeros_like(q0), full_data=True)
    dt = sim.get_physics_dt()
    PUNTA = torch.tensor([0.0384, 0.0, 0.214])
    ini = [t.data.root_pos_w.torch[0].cpu().clone() for t in tomates]

    objetivo = {}
    placa_obj = [-0.025]

    def paso():
        tgt = q0.clone()
        for nm, val in objetivo.items():
            tgt[:, jx[nm]] = val
        tgt[:, pid] = placa_obj[0]
        d_real = robot.data.joint_pos.torch[:, pid:pid + 1]
        tgt[:, fid] = torch.clamp(-args_cli.ganancia * d_real, min=th_min, max=th_max).expand(-1, 3)
        robot.set_joint_position_target_index(target=tgt)
        robot.write_data_to_sim()
        for t in tomates:
            t.write_data_to_sim()
        sim.step()
        robot.update(dt)
        for t in tomates:
            t.update(dt)
        if args_cli.pausa > 0:
            time.sleep(args_cli.pausa)

    def informe(etiqueta, detalle=False):
        pos = robot.data.body_link_pos_w.torch[0].cpu()
        quat = robot.data.body_link_quat_w.torch[0].cpu()
        pt = torch.stack([pos[i] + rotar(quat[i], PUNTA) for i in idedo]).mean(0)
        desv = float((robot.data.joint_pos.torch[0].cpu() - q0[0].cpu())[:6].abs().max())
        mov = max(float((t.data.root_pos_w.torch[0].cpu() - p0).norm()) for t, p0 in zip(tomates, ini))
        print(f"[L] {etiqueta:<9} | tomate_max_desplaz={mov:.4f} m | desv_brazo={desv:.5f} | tcp=({float(pt[0]):.3f}, {float(pt[1]):.3f}, {float(pt[2]):.3f})")
        if detalle:
            for i, (t, p0, (x, y, donde, _)) in enumerate(zip(tomates, ini, TOMATES)):
                c = t.data.root_pos_w.torch[0].cpu()
                r = math.hypot(x, y)
                print(f"[L]   tomate{i} ({donde:<7}) pos=({float(c[0]):.3f}, {float(c[1]):.3f}, {float(c[2]):.3f}) desplaz={float((c - p0).norm()):.4f} "
                      f"| distancia al eje del brazo={r:.3f} m, giro joint1 ~ {math.degrees(math.atan2(y, x)):.0f} deg")

    print("\n[L] === escena laboratorio (banda quieta) ===")
    print(f"[L] base a z={H}; mesa {MESA}; banda x {BANDA_X}, y {BANDA_Y}, superficie z={BANDA_Z}; bandejas x={BANDEJA_X}, y={BANDEJA_Y}; tomate d={args_cli.diametro} m, {args_cli.masa} kg")
    informe("inicio")
    for k in range(args_cli.pasos):
        paso()
        if k + 1 in (30, 120):
            informe(f"paso {k + 1}")
    informe("final", detalle=True)
    if args_cli.alcance:
        import json
        cin = json.load(open(os.path.expanduser(args_cli.cinematica)))
        rep = cin["reposo"]["q"]
        if rep is None:
            print("[A] el JSON no trae pose de reposo valida; abortando")
        else:
            home = {"joint2": rep[0], "joint3": rep[1], "joint5": rep[2]}

            def mover(dest, n, cb=None):
                p0 = {k: objetivo.get(k, 0.0) for k in dest}
                for k in range(n):
                    f = (k + 1) / n
                    for nm in dest:
                        objetivo[nm] = p0[nm] + f * (dest[nm] - p0[nm])
                    paso()
                    if cb:
                        cb(k)

            def tcp_mundo():
                pos = robot.data.body_link_pos_w.torch[0].cpu()
                quat = robot.data.body_link_quat_w.torch[0].cpu()
                return torch.stack([pos[i] + rotar(quat[i], PUNTA) for i in idedo]).mean(0)

            def desv_joints():
                q = robot.data.joint_pos.torch[0].cpu()
                return max(abs(float(q[jx[nm]]) - v) for nm, v in objetivo.items())

            def tz(tag, i):
                if i <= 1:
                    p0_ = tomates[0].data.root_pos_w.torch[0].cpu()
                    pt_ = tcp_mundo()
                    if tag == "agarre":
                        pos_ = robot.data.body_link_pos_w.torch[0].cpu()
                        quat_ = robot.data.body_link_quat_w.torch[0].cpu()
                        ct_ = tomates[0].data.root_pos_w.torch[0].cpu()
                        for k_, b_ in enumerate(idedo):
                            pk = pos_[b_] + rotar(quat_[b_], PUNTA)
                            dx_, dy_, dz_ = [float(pk[m] - ct_[m]) for m in range(3)]
                            h_ = (dx_ ** 2 + dy_ ** 2) ** 0.5
                            rs_ = max(0.035 ** 2 - dz_ ** 2, 0.0) ** 0.5
                            print(f"[D] t{i} dedo{k_+1} punta-centro: dx={dx_*1000:+.1f} dy={dy_*1000:+.1f} dz={dz_*1000:+.1f} mm | dist_horiz={h_*1000:.1f} mm vs radio_esfera_a_esa_altura={rs_*1000:.1f} mm")
                    print(f"[T] t{i} {tag:<14} tomate0=({float(p0_[0]):.3f}, {float(p0_[1]):.3f}, {float(p0_[2]):.3f}) tcp=({float(pt_[0]):.3f}, {float(pt_[1]):.3f}, {float(pt_[2]):.3f})")
            print("[A] --- alcance: reposo -> girar joint1 en reposo -> previo -> agarre (pinza abierta) -> previo ---")
            mover(dict(home, joint1=0.0), 150)
            p = tcp_mundo()
            print(f"[A] reposo   | tcp=({float(p[0]):.3f}, {float(p[1]):.3f}, {float(p[2]):.3f}) objetivo r={cin['reposo']['r']:.2f} z={cin['reposo']['z']:.2f} | desv_joint_max={desv_joints():.4f}")
            for tm in cin["tomates"]:
                i = tm["id"]
                x, y, donde, _ = TOMATES[i]
                if tm["agarre"] is None or tm["previo"] is None:
                    print(f"[A] tomate{i} ({donde}) SIN solucion de IK: se omite")
                    continue
                ag = dict(zip(("joint2", "joint3", "joint5"), tm["agarre"]))
                pv = dict(zip(("joint2", "joint3", "joint5"), tm["previo"]))
                before = [t_.data.root_pos_w.torch[0].cpu().clone() for t_ in tomates]
                tz("inicio", i)
                mover(home, 100)
                tz("en reposo", i)
                mover({"joint1": tm["q1"]}, 180)
                tz("girado", i)
                mover(pv, 120)
                tz("previo", i)
                mover(ag, 100)
                mover(ag, 40)
                tz("agarre", i)
                p = tcp_mundo()
                c = tomates[i].data.root_pos_w.torch[0].cpu()
                objetivo_tcp = (x, y, tm["z"])
                err = [(float(p[k]) - objetivo_tcp[k]) * 1000 for k in range(3)]
                mov_i = float((c - before[i]).norm()) * 1000
                movs = [(float((t_.data.root_pos_w.torch[0].cpu() - b_).norm()) * 1000, j) for j, (t_, b_) in enumerate(zip(tomates, before)) if j != i]
                mov_o = max([m for m, _ in movs] or [0.0])
                for m, j in movs:
                    if m > 5.0:
                        pj = tomates[j].data.root_pos_w.torch[0].cpu()
                        print(f"[A]   (durante tomate{i}) tomate{j} se movio {m:.0f} mm -> pos=({float(pj[0]):.3f}, {float(pj[1]):.3f}, {float(pj[2]):.3f})")
                print(f"[A] tomate{i} ({donde:<7}) | tcp=({float(p[0]):.3f}, {float(p[1]):.3f}, {float(p[2]):.3f}) error_mm=({err[0]:+.1f}, {err[1]:+.1f}, {err[2]:+.1f}) "
                      f"| tomate-tcp=({float(c[0] - p[0]):+.3f}, {float(c[1] - p[1]):+.3f}, {float(c[2] - p[2]):+.3f}) "
                      f"| tomate_movido_mm={mov_i:.1f} otros_max_mm={mov_o:.1f} | desv_joint_max={desv_joints():.4f}")
                def trz(k):
                    if k % 5 == 0:
                        c_ = tomates[0].data.root_pos_w.torch[0].cpu()
                        pb_ = robot.data.body_link_pos_w.torch[0].cpu()
                        d_ = (pb_ - c_).norm(dim=1)
                        j_ = int(d_.argmin())
                        pt_ = tcp_mundo()
                        print(f"[S] k={k:3d} tomate0=({float(c_[0]):.3f}, {float(c_[1]):.3f}, {float(c_[2]):.3f}) tcp_z={float(pt_[2]):.3f} | cuerpo_mas_cercano={robot.data.body_names[j_]} a {float(d_[j_])*1000:.0f} mm (z_cuerpo={float(pb_[j_][2]):.3f})")
                mover(pv, 100, cb=trz if i == 0 else None)
                tz("previo salida", i)
                print(f"[A]   tomate{i} tras subir: desplazado {float((tomates[i].data.root_pos_w.torch[0].cpu() - before[i]).norm()) * 1000:.1f} mm")
            mover(home, 100)
            mover({"joint1": 0.0}, 180)
            print("[A] === fin del alcance ===")
    if args_cli.agarre:
        import json
        cin = json.load(open(os.path.expanduser(args_cli.cinematica)))
        des = cin.get("destino")
        if des is None or des.get("suelta") is None:
            print("[G] el JSON no trae 'destino' con solucion: ejecuta ik_destino.py")
        else:
            ABRE, CIERRA = -0.025, 0.020
            rep = cin["reposo"]["q"]
            home = {"joint2": rep[0], "joint3": rep[1], "joint5": rep[2]}
            for nm in ("joint1", "joint2", "joint3", "joint5"):
                objetivo.setdefault(nm, float(q0[0, jx[nm]]))
            placa_obj[0] = ABRE
            tm = cin["tomates"][args_cli.tomate]
            i = tm["id"]
            ag = dict(zip(("joint2", "joint3", "joint5"), tm["agarre"]))
            pv = dict(zip(("joint2", "joint3", "joint5"), tm["previo"]))
            su = dict(zip(("joint2", "joint3", "joint5"), des["suelta"]))
            tom = tomates[i]

            def mover_g(dest, n):
                p0 = {k: objetivo[k] for k in dest}
                for k in range(n):
                    f = (k + 1) / n
                    for nm in dest:
                        objetivo[nm] = p0[nm] + f * (dest[nm] - p0[nm])
                    paso()

            def placa_g(val, n):
                p0 = placa_obj[0]
                for k in range(n):
                    placa_obj[0] = p0 + (k + 1) / n * (val - p0)
                    paso()

            def tcp_g():
                pos = robot.data.body_link_pos_w.torch[0].cpu()
                quat = robot.data.body_link_quat_w.torch[0].cpu()
                return torch.stack([pos[b] + rotar(quat[b], PUNTA) for b in idedo]).mean(0)

            def estado(etq):
                c = tom.data.root_pos_w.torch[0].cpu()
                p = tcp_g()
                q = robot.data.joint_pos.torch[0].cpu()
                print(f"[G] {etq:<22} | tomate=({float(c[0]):.3f}, {float(c[1]):.3f}, {float(c[2]):.3f}) tomate-tcp=({float(c[0] - p[0]) * 1000:+.0f}, {float(c[1] - p[1]) * 1000:+.0f}, {float(c[2] - p[2]) * 1000:+.0f}) mm "
                      f"| placa={float(q[pid]) * 1000:+.1f} mm dedos={[round(float(q[j]), 3) for j in fid]}")
                return c

            print(f"[G] --- agarre del tomate{i} ({TOMATES[i][2]}) -> suelta en x={des['x']}, y={des['y']} (tcp z={des['z']}) ---")
            z_ini = float(tom.data.root_pos_w.torch[0, 2].cpu())
            mover_g(dict(home, joint1=0.0), 100)
            mover_g({"joint1": tm["q1"]}, 180)
            mover_g(pv, 120)
            mover_g(ag, 100)
            mover_g(ag, 40)
            estado("listo para cerrar")
            placa_g(CIERRA, 150)
            placa_g(CIERRA, 100)
            estado("pinza cerrada")
            mover_g(pv, 150)
            mover_g(pv, 40)
            c = estado("subido")
            levantado = float(c[2]) - z_ini > 0.04
            mover_g(home, 150)
            mover_g(home, 30)
            estado("en reposo (con tomate)")
            mover_g({"joint1": des["q1"]}, 300)
            mover_g({"joint1": des["q1"]}, 30)
            estado("girado a la bandeja")
            mover_g(su, 150)
            mover_g(su, 40)
            estado("sobre la bandeja")
            placa_g(ABRE, 100)
            placa_g(ABRE, 150)
            c = estado("soltado")
            mover_g(home, 150)
            mover_g({"joint1": 0.0}, 200)
            cf = tom.data.root_pos_w.torch[0].cpu()
            cy = BANDEJA_Y[1]
            dentro = (BANDEJA_X - 0.125 + BANDEJA_T < float(cf[0]) < BANDEJA_X + 0.125 - BANDEJA_T
                      and cy - 0.125 + BANDEJA_T < float(cf[1]) < cy + 0.125 - BANDEJA_T and float(cf[2]) < 0.06)
            otros = max([float((t_.data.root_pos_w.torch[0].cpu() - p0_).norm()) * 1000 for j, (t_, p0_) in enumerate(zip(tomates, ini)) if j != i] or [0.0])
            print(f"[G] veredicto | levantado={levantado} | dentro_de_la_bandeja={dentro} | tomate_final=({float(cf[0]):.3f}, {float(cf[1]):.3f}, {float(cf[2]):.3f}) | otros_tomates_max_mm={otros:.1f}")
            print("[G] === fin del agarre ===")
    if args_cli.secuencia:
        import json
        cin = json.load(open(os.path.expanduser(args_cli.cinematica)))
        dess = cin.get("destinos")
        if dess is None or any(dess.get(str(k), {}).get("suelta") is None for k in range(4)):
            print("[Q] el JSON no trae 'destinos' con solucion para los 4 tomates: ejecuta ik_destinos.py")
        else:
            ABRE, CIERRA = -0.025, 0.020
            rep = cin["reposo"]["q"]
            home = {"joint2": rep[0], "joint3": rep[1], "joint5": rep[2]}
            for nm in ("joint1", "joint2", "joint3", "joint5"):
                objetivo.setdefault(nm, float(q0[0, jx[nm]]))
            placa_obj[0] = ABRE

            def mover_q(dest, n):
                p0 = {k: objetivo[k] for k in dest}
                for k in range(n):
                    f = (k + 1) / n
                    for nm in dest:
                        objetivo[nm] = p0[nm] + f * (dest[nm] - p0[nm])
                    paso()

            def placa_q(val, n):
                p0 = placa_obj[0]
                for k in range(n):
                    placa_obj[0] = p0 + (k + 1) / n * (val - p0)
                    paso()

            def pos_t(i):
                return tomates[i].data.root_pos_w.torch[0].cpu()

            def ciclo(i):
                tm = cin["tomates"][i]
                des = dess[str(i)]
                ag = dict(zip(("joint2", "joint3", "joint5"), tm["agarre"]))
                pv = dict(zip(("joint2", "joint3", "joint5"), tm["previo"]))
                su = dict(zip(("joint2", "joint3", "joint5"), des["suelta"]))
                z_ini = float(pos_t(i)[2])
                mover_q(dict(home, joint1=0.0), 100)
                mover_q({"joint1": tm["q1"]}, 180)
                mover_q(pv, 120)
                mover_q(ag, 100)
                mover_q(ag, 40)
                placa_q(CIERRA, 150)
                placa_q(CIERRA, 100)
                mover_q(pv, 150)
                mover_q(pv, 40)
                levantado = float(pos_t(i)[2]) - z_ini > 0.04
                mover_q(home, 150)
                mover_q({"joint1": des["q1"]}, 300)
                mover_q({"joint1": des["q1"]}, 30)
                mover_q(su, 150)
                mover_q(su, 40)
                placa_q(ABRE, 100)
                placa_q(ABRE, 150)
                mover_q(home, 150)
                mover_q({"joint1": 0.0}, 200)
                c = pos_t(i)
                cy = min(BANDEJA_Y, key=lambda v: abs(v - des["y"]))
                dentro = (BANDEJA_X - 0.125 + BANDEJA_T < float(c[0]) < BANDEJA_X + 0.125 - BANDEJA_T
                          and cy - 0.125 + BANDEJA_T < float(c[1]) < cy + 0.125 - BANDEJA_T and float(c[2]) < 0.06)
                print(f"[Q] tomate{i} -> bandeja y={cy:+.2f} | levantado={levantado} | dentro={dentro} | final=({float(c[0]):.3f}, {float(c[1]):.3f}, {float(c[2]):.3f}) | previsto=({des['x']:.3f}, {des['y']:.3f})")
                return levantado and dentro

            print("[Q] --- secuencia: tomates 0..3 de la banda -> bandejas (reparto por color, supuesto) ---")
            res = [ciclo(i) for i in range(4)]
            finales = [pos_t(i) for i in range(len(tomates))]
            dmin, par = 9.0, None
            for a_ in range(len(tomates)):
                for b_ in range(a_ + 1, len(tomates)):
                    dd = float((finales[a_] - finales[b_]).norm())
                    if dd < dmin:
                        dmin, par = dd, (a_, b_)
            fijos = max(float((finales[j] - ini[j]).norm()) * 1000 for j in (4, 5, 6))
            print(f"[Q] distancia minima entre tomates (centros)={dmin * 1000:.0f} mm entre tomate{par[0]} y tomate{par[1]} (diametro {args_cli.diametro * 1000:.0f} mm) | tomates de bandeja 4-6 movidos max={fijos:.1f} mm")
            print(f"[Q] veredicto | {sum(res)}/4 tomates entregados | todos={all(res)}")
            print("[Q] === fin de la secuencia ===")
    print("[L] === fin ===")
    if args_cli.esperar:
        print("[L] ventana abierta. Ctrl+C en la terminal para salir.")
        while simulation_app.is_running():
            paso()
            time.sleep(0.02)


if __name__ == "__main__":
    main()
    simulation_app.close()
