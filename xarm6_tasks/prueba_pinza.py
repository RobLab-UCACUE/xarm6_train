"""Prueba manual de la pinza: coloca el tomate en la punta, cierra y sube el brazo. Sin entrenamiento.

Uso (desde ~/IsaacLab):
  PYTHONPATH=$HOME/xarm6_lab ./isaaclab.sh -p ~/xarm6_lab/xarm6_tasks/prueba_pinza.py --headless --enable_cameras --video
Opciones utiles: --offset 0.20 (altura de la punta), --signo 1 (si el brazo baja en vez de subir).
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--offset", type=float, default=None, help="OFFSET_EFECTOR a probar (m); por defecto el del cfg")
parser.add_argument("--signo", type=float, default=-1.0, help="sentido de joint2 para subir (-1 o 1)")
parser.add_argument("--fijar", type=int, default=25, help="pasos que se mantiene el tomate en la punta mientras cierra")
parser.add_argument("--video", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import os  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

from xarm6_tasks.registro import registrar  # noqa: E402

registrar()
TAREA = "Xarm6-Pinza3-Tomate-v0"

cfg = parse_env_cfg(TAREA, device="cuda:0", num_envs=1)
cfg.episode_length_s = 120.0
cfg.terminations.object_dropping = None  # que no reinicie al caer el tomate
cfg.terminations.joint4_giro = None
if args.offset is not None:
    cfg.scene.ee_frame.target_frames[0].offset.pos = [0.0, 0.0, args.offset]

env = gym.make(TAREA, cfg=cfg, render_mode="rgb_array" if args.video else None)
if args.video:
    carpeta = os.path.expanduser("~/xarm6_lab/logs/prueba_pinza")
    env = gym.wrappers.RecordVideo(env, video_folder=carpeta, step_trigger=lambda s: s == 0, video_length=400, disable_logger=True)
    print(f"[prueba] video en {carpeta}")
u = env.unwrapped


def T(x):
    return x.torch if hasattr(x, "torch") else x


def pos_punta():
    return T(u.scene["ee_frame"].data.target_pos_w)[:, 0, :]


def pos_tomate():
    return T(u.scene["object"].data.root_pos_w)


def poner_tomate(p):
    """Teletransporta el tomate a p (n,3) con velocidad cero. Prueba los nombres de la API segun la version."""
    obj = u.scene["object"]
    pose = torch.cat([p, torch.tensor([[0.0, 0.0, 0.0, 1.0]], device=p.device)], dim=1)
    vel = torch.zeros(p.shape[0], 6, device=p.device)
    def llamar(nombres, clave, dato):
        for nombre in nombres:
            if hasattr(obj, nombre):
                f = getattr(obj, nombre)
                try:
                    f(**{clave: dato})  # API nueva: solo argumentos con nombre
                except TypeError:
                    f(dato)  # API vieja: posicional
                return
        raise RuntimeError(f"No encontre {nombres}; pasame dir(env.unwrapped.scene['object'])")

    llamar(("write_root_pose_to_sim_index", "write_root_pose_to_sim"), "root_pose", pose)
    llamar(("write_root_velocity_to_sim_index", "write_root_velocity_to_sim"), "root_velocity", vel)

robot = u.scene["robot"]
id_placa = robot.find_joints("placa_joint")[0][0]


def placa():
    return float(T(robot.data.joint_pos)[0, id_placa])


def paso(brazo_j2, cierra):
    a = torch.zeros(1, 7, device=u.device)
    a[0, 1] = brazo_j2
    a[0, 6] = -1.0 if cierra else 1.0
    env.step(a)


env.reset()
for _ in range(30):  # que el brazo se asiente en la pose de reposo
    paso(0.0, False)

p0 = pos_punta().clone()
print(f"[prueba] punta en reposo (mundo): {p0[0].tolist()}")
print(f"[prueba] placa abierta: {placa():.4f} m")

# Fase 1: tomate en la punta y cierre
for k in range(60):
    if k < args.fijar:
        poner_tomate(pos_punta())
    paso(0.0, True)
d_cierre = float(torch.norm(pos_tomate() - pos_punta()))
print(f"[prueba] tras cerrar: placa={placa():.4f} m, distancia tomate-punta={d_cierre:.3f} m, z tomate={float(pos_tomate()[0, 2]):.3f}")

# Fase 2: subir el brazo (joint2) manteniendo la pinza cerrada
z_ini = float(pos_punta()[0, 2])
for k in range(80):
    paso(args.signo * min(1.0, k / 40.0), True)
z_fin = float(pos_punta()[0, 2])
d_fin = float(torch.norm(pos_tomate() - pos_punta()))
z_tom = float(pos_tomate()[0, 2])
print(f"[prueba] la punta se movio en z: {z_fin - z_ini:+.3f} m (si es negativo, repite con --signo {-args.signo:+.0f})")
print(f"[prueba] al final: distancia tomate-punta={d_fin:.3f} m, z tomate={z_tom:.3f} m")

if abs(z_fin - z_ini) < 0.02:
    print("[prueba] RESULTADO: el brazo casi no subio; no se puede concluir. Prueba con --signo opuesto.")
elif d_fin < 0.05 and z_tom > 0.10:
    print("[prueba] RESULTADO: SOSTIENE el tomate. La pinza sirve; el problema esta en los rewards.")
else:
    print("[prueba] RESULTADO: NO SOSTIENE. Revisa pinza (fuerza de dedos, 0.25), friccion o --offset.")

env.close()
app.close()
