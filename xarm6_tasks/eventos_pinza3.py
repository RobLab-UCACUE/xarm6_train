"""Eventos propios (B1+, 17-nov): liga L2 = algunos episodios empiezan con el brazo sobre el tomate."""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg


def empezar_en_previo(env, env_ids: torch.Tensor, prob: float, q: dict, cerrar: bool = False, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Con probabilidad `prob`, pone las articulaciones de `q` (nombre -> rad) y velocidad 0; el resto queda por defecto.
    Igual que reset_joints_by_offset: escribe posicion y velocidad, no objetivos (la accion los fija en el paso siguiente)."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    sel = env_ids[torch.rand(len(env_ids), device=env_ids.device) < prob]
    if len(sel) == 0:
        return
    jp = asset.data.default_joint_pos.torch[sel].clone()
    for nombre, valor in q.items():
        ids, _ = asset.find_joints(nombre)
        jp[:, ids[0]] = valor
    asset.write_joint_position_to_sim_index(position=jp, env_ids=sel)
    asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=sel)
    if cerrar:  # L4: nota para la accion de la pinza (su reset va DESPUES de los eventos, _reset_idx l. 375 -> 385)
        m = getattr(env, "_l4_cerrada", None)
        if m is None:
            m = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            env._l4_cerrada = m
        m[sel] = True


def muestrear_anillo(n: int, r_min: float, r_max: float, ang_deg, device):
    """Sortea n puntos (x, y) en un sector de anillo centrado en la base del robot (0, 0), en el marco del entorno.
    Area uniforme (r = sqrt(U(r_min^2, r_max^2))); angulo uniforme en ang_deg = (min, max) grados; 0 = +x, + = hacia +y."""
    u = torch.rand(n, device=device)
    r = torch.sqrt(r_min ** 2 + u * (r_max ** 2 - r_min ** 2))
    a = torch.deg2rad(ang_deg[0] + torch.rand(n, device=device) * (ang_deg[1] - ang_deg[0]))
    return r * torch.cos(a), r * torch.sin(a)


def reset_tomate_anillo(env, env_ids: torch.Tensor, r_min: float, r_max: float, ang_deg, asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
                       banda_x=None, banda_y=None, z_banda=None, z_mesa=None, margen: float = 0.06):
    """11-dic: coloca el tomate en un sector de anillo (radio y angulo respecto a la base) en vez del rectangulo de pose_range.
    Debe ir DESPUES de reset_object_position (que deja velocidad por defecto); aqui solo se sobrescribe la pose.
    Sin banda_x (por defecto): conserva la altura por defecto (sobre la banda) y suma el origen del entorno, como siempre.
    15-dic alturas (XARM_ALTURAS=1, con banda_x/banda_y/z_banda/z_mesa): el tomate se apoya en la banda si su centro cae dentro de la banda
    recortada en `margen`, y en la mesa si cae fuera de la banda ensanchada en `margen`; la franja intermedia se vuelve a sortear.
    Guarda en env._z0_tomate la z de reposo (centro, apoyado) de cada entorno y en env._z_banda_ref la de la banda."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    pose = asset.data.default_root_pose.torch[env_ids].clone()
    x, y = muestrear_anillo(len(env_ids), r_min, r_max, ang_deg, pose.device)
    org = env.scene.env_origins[env_ids]
    if banda_x is None:
        pose[:, 2] = pose[:, 2] + org[:, 2]
    else:
        def clasifica(xx, yy):
            dentro = (xx > banda_x[0] + margen) & (xx < banda_x[1] - margen) & (yy > banda_y[0] + margen) & (yy < banda_y[1] - margen)
            fuera = (xx < banda_x[0] - margen) | (xx > banda_x[1] + margen) | (yy < banda_y[0] - margen) | (yy > banda_y[1] + margen)
            return dentro, fuera

        dentro, fuera = clasifica(x, y)
        for _ in range(50):
            mal = ~(dentro | fuera)
            if not bool(mal.any()):
                break
            xn, yn = muestrear_anillo(int(mal.sum()), r_min, r_max, ang_deg, pose.device)
            x[mal] = xn
            y[mal] = yn
            dentro, fuera = clasifica(x, y)
        z_rep = torch.where(dentro, torch.full_like(x, z_banda), torch.full_like(x, z_mesa))  # lo que quedara en la franja tras 50 intentos cuenta como mesa
        pose[:, 2] = z_rep + 0.002 + org[:, 2]  # nace 2 mm sobre su apoyo, como el tomate sobre la banda
        if not hasattr(env, "_z0_tomate"):
            env._z0_tomate = torch.full((env.num_envs,), float(z_banda), device=env.device)
        env._z0_tomate[env_ids] = z_rep
        env._z_banda_ref = float(z_banda)
    pose[:, 0] = org[:, 0] + x
    pose[:, 1] = org[:, 1] + y
    if not hasattr(env, "_tomate_xy"):
        env._tomate_xy = torch.zeros(env.num_envs, 2, device=env.device)
    env._tomate_xy[env_ids, 0] = x
    env._tomate_xy[env_ids, 1] = y
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)


def empezar_sobre_tomate(env, env_ids: torch.Tensor, prob: float, tabla: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Curriculo inverso por posicion: con probabilidad `prob`, el brazo empieza en la pose previa (10 cm sobre el agarre) del tomate sorteado.
    q1 = atan2(y, x); q2, q3, q5 por interpolacion lineal de la tabla (r) calculada con la IK; q4, q6 y la pinza quedan por defecto.
    Debe ir DESPUES de reset_tomate_anillo (lee env._tomate_xy) y de los reinicios de articulaciones."""
    import json, os
    if not hasattr(env, "_tomate_xy"):
        return
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    sel = env_ids[torch.rand(len(env_ids), device=env_ids.device) < prob]
    if len(sel) == 0:
        return
    if not hasattr(env, "_tabla_previo"):
        d = json.load(open(os.path.expanduser(tabla)))
        rr = torch.tensor(d["r"], device=env.device, dtype=torch.float32)
        qq = torch.tensor([d["q2"], d["q3"], d["q5"]], device=env.device, dtype=torch.float32).T
        env._tabla_previo = (rr, qq)
    rr, qq = env._tabla_previo
    xy = env._tomate_xy[sel]
    r = torch.linalg.norm(xy, dim=1)
    q1 = torch.atan2(xy[:, 1], xy[:, 0])
    tt = ((r - rr[0]) / (rr[1] - rr[0])).clamp(0.0, len(rr) - 1.001)
    i0 = tt.floor().long()
    fr = (tt - i0)[:, None]
    Q = qq[i0] * (1 - fr) + qq[i0 + 1] * fr
    jp = asset.data.default_joint_pos.torch[sel].clone()
    for nombre, val in (("joint1", q1), ("joint2", Q[:, 0]), ("joint3", Q[:, 1]), ("joint5", Q[:, 2])):
        ids, _ = asset.find_joints(nombre)
        jp[:, ids[0]] = val
    asset.write_joint_position_to_sim_index(position=jp, env_ids=sel)
    asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=sel)
