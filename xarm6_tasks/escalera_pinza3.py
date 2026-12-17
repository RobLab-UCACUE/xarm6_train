"""17-dic: escalones de altura variable (XARM_ESCALERA=1).

Dos eventos de reinicio, que deben ir en este orden:
  1. reset_escalones: sortea la altura de la cara superior de cada escalon (independiente por escalon y por entorno) y mueve
     la caja cinematica correspondiente, de modo que su cara superior quede a esa altura.
  2. reset_tomate_anillo_escalera: coloca el tomate en el sector de anillo; si su centro cae dentro de un escalon (con margen) se
     apoya en el; si cae fuera de la huella (con margen) se apoya en la mesa (z = 0); la franja intermedia se vuelve a sortear.
     Guarda en env._z0_tomate la z de reposo (centro del tomate apoyado), como hacia reset_tomate_anillo, y en
     env._escalon_tomate el indice del escalon (-1 = mesa).
Los escalones se reparten a lo largo de y dentro de la huella de la banda (x_rango, y_bordes)."""
from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

from xarm6_tasks.eventos_pinza3 import muestrear_anillo


def reset_escalones(env, env_ids: torch.Tensor, h_min: float, h_max: float, alto: float, nombres, dif_min: float = 0.0):
    """Sortea h ~ U(h_min, h_max) (m, cara superior) por escalon y entorno y escribe la pose de cada caja (alto `alto`, centro en h - alto/2).
    Con dif_min > 0, los escalones contiguos (i, i+1) difieren al menos dif_min: los entornos que no lo cumplen se vuelven a sortear (hasta 200 veces;
    si alguno sigue sin cumplirlo, error). Guarda env._h_escalon (num_envs, n_escalones)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    n = len(env_ids)
    k = len(nombres)
    if not hasattr(env, "_h_escalon"):
        env._h_escalon = torch.zeros(env.num_envs, k, device=env.device)
    org = env.scene.env_origins[env_ids]
    hs = h_min + (h_max - h_min) * torch.rand(n, k, device=env.device)
    if dif_min > 0.0:
        for _ in range(200):
            mal = ((hs[:, 1:] - hs[:, :-1]).abs() < dif_min).any(dim=1)
            if not bool(mal.any()):
                break
            hs[mal] = h_min + (h_max - h_min) * torch.rand(int(mal.sum()), k, device=env.device)
        if bool((((hs[:, 1:] - hs[:, :-1]).abs() < dif_min).any(dim=1)).any()):
            raise RuntimeError("reset_escalones: no se logro la diferencia minima entre escalones contiguos en 200 intentos (rango demasiado estrecho)")
    for i, nom in enumerate(nombres):
        h = hs[:, i]
        env._h_escalon[env_ids, i] = h
        asset = env.scene[nom]
        pose = asset.data.default_root_pose.torch[env_ids].clone()  # x, y locales del entorno; la z se sobrescribe
        pose[:, 0] = pose[:, 0] + org[:, 0]
        pose[:, 1] = pose[:, 1] + org[:, 1]
        pose[:, 2] = h - 0.5 * alto + org[:, 2]
        asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)


def reset_tomate_anillo_escalera(env, env_ids: torch.Tensor, r_min: float, r_max: float, ang_deg, x_rango, y_bordes, r_tomate: float,
                                 margen: float = 0.06, z_banda_ref: float = 0.122, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")):
    """Coloca el tomate en un sector de anillo y lo apoya en el escalon donde cae su centro, o en la mesa si cae fuera de la huella.
    Debe ir DESPUES de reset_object_position y de reset_escalones (lee env._h_escalon).
    Escalon i: x en (x_rango[0] + margen, x_rango[1] - margen) y y en (y_bordes[i] + margen, y_bordes[i+1] - margen).
    Mesa: fuera de la huella ensanchada en `margen`. La franja intermedia (incluida la que separa dos escalones) se vuelve a sortear."""
    if not hasattr(env, "_h_escalon"):
        raise RuntimeError("reset_tomate_anillo_escalera necesita que reset_escalones se ejecute antes (env._h_escalon no existe)")
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    pose = asset.data.default_root_pose.torch[env_ids].clone()
    x, y = muestrear_anillo(len(env_ids), r_min, r_max, ang_deg, pose.device)
    org = env.scene.env_origins[env_ids]
    n_esc = len(y_bordes) - 1

    def clasifica(xx, yy):
        en_x = (xx > x_rango[0] + margen) & (xx < x_rango[1] - margen)
        esc = torch.full(xx.shape, -1, dtype=torch.long, device=xx.device)
        for i in range(n_esc):
            en_y = (yy > y_bordes[i] + margen) & (yy < y_bordes[i + 1] - margen)
            esc = torch.where(en_x & en_y, torch.full_like(esc, i), esc)
        fuera = (xx < x_rango[0] - margen) | (xx > x_rango[1] + margen) | (yy < y_bordes[0] - margen) | (yy > y_bordes[-1] + margen)
        return esc, fuera

    esc, fuera = clasifica(x, y)
    for _ in range(50):
        mal = (esc < 0) & ~fuera
        if not bool(mal.any()):
            break
        xn, yn = muestrear_anillo(int(mal.sum()), r_min, r_max, ang_deg, pose.device)
        x[mal] = xn
        y[mal] = yn
        esc, fuera = clasifica(x, y)
    h = env._h_escalon[env_ids]  # (n, n_esc)
    z_esc = h.gather(1, esc.clamp(min=0).unsqueeze(1)).squeeze(1) + r_tomate
    z_rep = torch.where(esc >= 0, z_esc, torch.full_like(x, r_tomate))  # lo que quedara en la franja tras 50 intentos cuenta como mesa (como en reset_tomate_anillo)
    pose[:, 2] = z_rep + 0.002 + org[:, 2]  # nace 2 mm sobre su apoyo
    if not hasattr(env, "_z0_tomate"):
        env._z0_tomate = torch.full((env.num_envs,), float(z_banda_ref), device=env.device)
    env._z0_tomate[env_ids] = z_rep
    if not hasattr(env, "_escalon_tomate"):
        env._escalon_tomate = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    env._escalon_tomate[env_ids] = esc
    env._z_banda_ref = float(z_banda_ref)  # compatibilidad con el evento anterior; sin significado con escalones
    pose[:, 0] = org[:, 0] + x
    pose[:, 1] = org[:, 1] + y
    if not hasattr(env, "_tomate_xy"):
        env._tomate_xy = torch.zeros(env.num_envs, 2, device=env.device)
    env._tomate_xy[env_ids, 0] = x
    env._tomate_xy[env_ids, 1] = y
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
