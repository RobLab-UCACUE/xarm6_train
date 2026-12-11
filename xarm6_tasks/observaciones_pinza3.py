"""Observaciones propias del entorno Xarm6-Pinza3-Tomate-v0."""
from __future__ import annotations

import os

import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.manager_based.manipulation.lift.mdp import observations as _obs_lift


def _tensor(x):
    """En esta version los datos pueden venir envueltos (.torch)."""
    return x.torch if hasattr(x, "torch") else x


def objeto_menos_punta(
    env,
    dz_obj: float = 0.017,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """3-dic (E): (punto de agarre del tomate) - (punta de la pinza), en el marco raiz del robot (m).
    Punto de agarre = centro del tomate - dz_obj en z (igual que pre_agarre y ee_a_punto_agarre).
    Misma transformacion de marco que mdp.object_position_in_robot_root_frame."""
    robot = env.scene[robot_cfg.name]
    obj = env.scene[object_cfg.name]
    ee = env.scene[ee_frame_cfg.name]
    objetivo = _tensor(obj.data.root_pos_w)[:, :3].clone()
    objetivo[:, 2] -= dz_obj
    punta = _tensor(ee.data.target_pos_w)[..., 0, :]
    raiz_p, raiz_q = _tensor(robot.data.root_pos_w), _tensor(robot.data.root_quat_w)
    objetivo_b, _ = _obs_lift.subtract_frame_transforms(raiz_p, raiz_q, objetivo)
    punta_b, _ = _obs_lift.subtract_frame_transforms(raiz_p, raiz_q, punta)
    objetivo_b = objetivo_b + _error_tomate(env, objetivo_b)  # 9-dic: error opcional (cero por defecto)
    return objetivo_b - punta_b


def _sigma_m(nombre):
    try:
        return float(os.environ.get(nombre, "0")) / 100.0
    except ValueError:
        return 0.0


def _error_tomate(env, like):
    """9-dic: error de posicion (m, marco raiz) que se suma a la posicion del tomate que ve la politica.
    Vibracion: nuevo sorteo en cada paso. Desfase fijo: sorteado al empezar cada episodio.
    Compartido por object_position y objeto_menos_punta dentro del mismo paso. Sin variables = ceros."""
    s_vib = _sigma_m("XARM_ERR_VIB_CM")
    s_bias = _sigma_m("XARM_ERR_BIAS_CM")
    if s_vib == 0.0 and s_bias == 0.0:
        return torch.zeros_like(like)
    clave = (int(env.common_step_counter), int(env.episode_length_buf.sum().item()))
    cache = getattr(env, "_xarm_err_cache", None)
    if cache is not None and cache[0] == clave and cache[1].shape == like.shape:
        return cache[1]
    bias = getattr(env, "_xarm_err_bias", None)
    if bias is None or bias.shape != like.shape:
        bias = torch.randn_like(like) * s_bias
    else:
        nuevo = env.episode_length_buf == 0
        if bool(nuevo.any()):
            bias = bias.clone()
            bias[nuevo] = (torch.randn_like(like) * s_bias)[nuevo]
    env._xarm_err_bias = bias
    err = bias + torch.randn_like(like) * s_vib
    env._xarm_err_cache = (clave, err)
    return err


def object_position_con_error(
    env,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """9-dic: igual que mdp.object_position_in_robot_root_frame, mas el error de posicion (cero por defecto)."""
    pos = _obs_lift.object_position_in_robot_root_frame(env, robot_cfg, object_cfg)
    return pos + _error_tomate(env, pos)
