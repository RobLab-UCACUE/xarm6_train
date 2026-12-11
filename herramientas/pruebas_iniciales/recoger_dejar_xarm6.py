"""Recoger y dejar con el xArm6 en Xarm6-Lift-Cubo-v0: secuencia fija, sin aprendizaje (11-nov)."""
import argparse
import math
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Recoger y dejar (secuencia fija)")
parser.add_argument("--num_envs", type=int, default=2)
parser.add_argument("--cubo_x", type=float, default=0.41, help="x del cubo (m); solo esta prueba")
parser.add_argument("--j2_abajo", type=float, default=0.69, help="joint2 al bajar (rad)")
parser.add_argument("--j3", type=float, default=-0.8, help="joint3 fijo (rad); joint5 = -(joint2+joint3)")
parser.add_argument("--giro", type=float, default=0.5, help="giro de joint1 para transportar (rad)")
parser.add_argument("--pausa", type=float, default=0.0)
parser.add_argument("--esperar", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

from xarm6_tasks.registro import registrar

registrar()

from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

TAREA = "Xarm6-Lift-Cubo-v0"
ESC = 0.5  # scale de la accion del brazo (objetivo = pose cero + ESC * accion)


def T(x):
    return x.torch if hasattr(x, "torch") else x


def fmt(v):
    return "(" + ", ".join(f"{float(a):.3f}" for a in v) + ")"


def main():
    cfg = parse_env_cfg(TAREA, device=args_cli.device, num_envs=args_cli.num_envs)
    cfg.events.reset_object_position = None  # sin azar en la posicion del cubo
    cfg.episode_length_s = 120.0  # la secuencia dura ~20 s
    L = cfg.scene.object.spawn.size[0]
    cfg.scene.object.init_state.pos = (args_cli.cubo_x, 0.0, L / 2 + 0.002)
    env = gym.make(TAREA, cfg=cfg)
    env.reset()
    u = env.unwrapped
    robot, cubo, ee = u.scene["robot"], u.scene["object"], u.scene["ee_frame"]
    jx = {n: i for i, n in enumerate(robot.data.joint_names)}
    bx = {n: i for i, n in enumerate(robot.data.body_names)}
    izq, der = bx["left_finger"], bx["right_finger"]

    pose = {"j1": 0.0, "j2": 0.0, "j3": 0.0, "g": 1.0}  # g: +1 abre, -1 cierra
    estado = {"paso": 0, "fin": [], "c_prev": (T(cubo.data.root_pos_w)[0] - T(u.scene.env_origins)[0]).clone()}

    def un_paso(p):
        a = torch.zeros(args_cli.num_envs, 7, device=u.device)
        a[:, 0] = p["j1"] / ESC
        a[:, 1] = p["j2"] / ESC
        a[:, 2] = p["j3"] / ESC
        a[:, 4] = -(p["j2"] + p["j3"]) / ESC  # mantiene la pinza hacia abajo
        a[:, 6] = p["g"]
        with torch.inference_mode():
            _, rew, term, trunc, _ = env.step(a)
        estado["paso"] += 1
        if bool(term[0]) or bool(trunc[0]):
            estado["fin"].append((estado["paso"], bool(term[0]), bool(trunc[0])))
        if args_cli.pausa > 0:
            time.sleep(args_cli.pausa)
        return float(rew[0])

    def informe(nombre, r):
        o = T(u.scene.env_origins)[0]
        c = T(cubo.data.root_pos_w)[0] - o
        e = T(ee.data.target_pos_w)[0, 0] - o
        bp = T(robot.data.body_link_pos_w)[0] - o
        zmar = float(min(bp[izq][2], bp[der][2]))
        drive = float(T(robot.data.joint_pos)[0][jx["drive_joint"]])
        mov = float((c - estado["c_prev"]).norm())
        estado["c_prev"] = c.clone()
        print(
            f"[P] {nombre:<12} paso={estado['paso']:>4} | cubo={fmt(c)} | cubo-ee={fmt(c - e)}"
            f" | z_marcos_dedos={zmar:.3f} | drive={drive:.3f} | cubo_movido_en_fase={mov:.3f} | rew={r:.4f}"
        )
        return c

    def mover(nombre, n, **dest):
        ini = dict(pose)
        fin = {**pose, **dest}
        r = 0.0
        for k in range(n):
            f = (k + 1) / n
            r = un_paso({key: ini[key] + f * (fin[key] - ini[key]) for key in ini})
        pose.update(fin)
        return informe(nombre, r)

    J2B = args_cli.j2_abajo
    print(f"[P] cubo en x={args_cli.cubo_x}, lado={L}, j2_abajo={J2B}, j3={args_cli.j3}, giro={args_cli.giro}")
    informe("inicio", 0.0)
    mover("preparar", 100, j3=args_cli.j3)
    mover("bajar", 150, j2=J2B)
    mover("asentar", 30)
    mover("cerrar", 120, g=-1.0)
    mover("subir", 150, j2=0.0)
    mover("transportar", 150, j1=args_cli.giro)
    mover("bajar_2", 150, j2=J2B)
    mover("asentar_2", 30)
    mover("soltar", 80, g=1.0)
    c = mover("subir_libre", 150, j2=0.0)

    ey = args_cli.cubo_x * math.sin(args_cli.giro)
    ex = args_cli.cubo_x * math.cos(args_cli.giro)
    print(f"[P] final: cubo={fmt(c)} | esperado si giro limpio: x~{ex:.3f}, y~{ey:.3f}, z~{L / 2 + 0.002:.3f}")
    print(f"[P] fines de episodio (paso, terminated, truncated): {estado['fin']}")

    if args_cli.esperar:
        while simulation_app.is_running():
            un_paso(pose)
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
