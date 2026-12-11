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
