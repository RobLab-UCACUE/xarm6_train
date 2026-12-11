"""Implementacion: JointPositionAction + suavizado exponencial (EMA) del objetivo.
objetivo = alpha * objetivo_nuevo + (1 - alpha) * objetivo_anterior
Al reiniciar: objetivo_anterior = posicion actual. La configuracion vive en accion_suave_cfg.py
(se separa para no importar esta clase antes de arrancar Isaac Sim)."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from xarm6_tasks.accion_suave_cfg import JointPositionEMAActionCfg


class JointPositionEMAAction(JointPositionAction):
    """JointPositionAction + suavizado exponencial del objetivo."""

    def __init__(self, cfg: JointPositionEMAActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        if not 0.0 < float(cfg.alpha) <= 1.0:
            raise ValueError(f"alpha debe estar en (0, 1]; recibido {cfg.alpha}")
        self._alpha = float(cfg.alpha)
        self._objetivo_prev = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()
        print(f"[accion_suave] EMA activa: alpha={self._alpha}")

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        suave = self._alpha * self._processed_actions + (1.0 - self._alpha) * self._objetivo_prev
        self._processed_actions = suave
        self._objetivo_prev = suave.clone()

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        q = self._asset.data.joint_pos.torch[:, self._joint_ids]
        if env_ids is None:
            self._objetivo_prev[:] = q
        else:
            self._objetivo_prev[env_ids] = q[env_ids]
