"""Accion binaria de la pinza v2: placa movil prismatica + 3 dedos acoplados por codigo."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers.action_manager import ActionTerm
from isaaclab.managers.manager_term_cfg import ActionTermCfg
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class AcoplePinza3(ActionTerm):
    """Accion binaria de la pinza v2: negativa cierra la placa, cero o positiva la abre. Los dedos siguen la placa real."""

    def __init__(self, cfg: AcoplePinza3Cfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        ids_placa, nombres_placa = self._asset.find_joints([cfg.placa_joint])
        ids_dedos, nombres_dedos = self._asset.find_joints(list(cfg.dedo_joints))
        if len(ids_placa) != 1 or len(ids_dedos) != len(cfg.dedo_joints):
            raise ValueError(f"No se resolvieron las articulaciones: placa={nombres_placa} dedos={nombres_dedos}")
        self._id_placa = ids_placa[0]
        self._joint_ids = list(ids_placa) + list(ids_dedos)
        self._joint_names = list(nombres_placa) + list(nombres_dedos)
        self._n_dedos = len(ids_dedos)
        self._raw_actions = torch.zeros(self.num_envs, 1, device=self.device)
        self._processed_actions = torch.zeros(self.num_envs, 1 + self._n_dedos, device=self.device)
        self._placa_obj = torch.full((self.num_envs,), float(cfg.placa_abre), device=self.device)
        self._cerrada = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # B1: estado del cierre automatico
        self._gracia = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # L4: pasos sin reabrir tras empezar agarrado
        self._placa_cmd = torch.full((self.num_envs,), float(cfg.placa_abre), device=self.device)  # objetivo de placa con rampa (placa_vel_max)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed_actions

    @property
    def IO_descriptor(self):
        super().IO_descriptor
        self._IO_descriptor.shape = (self.action_dim,)
        self._IO_descriptor.dtype = str(self.raw_actions.dtype)
        self._IO_descriptor.action_type = "JointAction"
        self._IO_descriptor.joint_names = self._joint_names
        return self._IO_descriptor

    def process_actions(self, actions: torch.Tensor):
        self._raw_actions[:] = actions
        if self.cfg.auto_cierre:
            cierra = self._decidir_cierre_auto()  # B1: se ignora la accion de la politica
        elif self.cfg.pestillo_politica:
            orden = actions[:, 0] < 0
            if self.cfg.pestillo_dist_max > 0.0:  # 18-dic: compuerta, la orden de cerrar solo cuenta con la punta cerca del tomate
                tomate = self._env.scene[self.cfg.object_name].data.root_pos_w.torch
                punta = self._env.scene[self.cfg.ee_frame_name].data.target_pos_w.torch[..., 0, :]
                orden = orden & (torch.linalg.norm(tomate - punta, dim=1) < self.cfg.pestillo_dist_max)
            self._cerrada = self._cerrada | orden  # pestillo: cerrada hasta el reinicio del episodio
            cierra = self._cerrada
        else:
            cierra = actions[:, 0] < 0
        self._placa_obj = torch.where(
            cierra,
            torch.full_like(self._placa_obj, float(self.cfg.placa_cierra)),
            torch.full_like(self._placa_obj, float(self.cfg.placa_abre)),
        )
        if self.cfg.placa_vel_max > 0.0:  # limite de velocidad: el objetivo avanza como mucho vel_max * step_dt por paso de politica
            paso = float(self.cfg.placa_vel_max) * float(self._env.step_dt)
            self._placa_cmd = self._placa_cmd + torch.clamp(self._placa_obj - self._placa_cmd, -paso, paso)
        else:
            self._placa_cmd = self._placa_obj.clone()

    def _decidir_cierre_auto(self) -> torch.Tensor:
        """B1 (andamio): cierra con la punta centrada bajo el ecuador del tomate; reabre si lo pierde."""
        tomate = self._env.scene[self.cfg.object_name].data.root_pos_w.torch
        punta = self._env.scene[self.cfg.ee_frame_name].data.target_pos_w.torch[..., 0, :]
        d = tomate - punta
        dxy = torch.linalg.norm(d[:, :2], dim=1)
        dz = d[:, 2]  # >0: punta por debajo del centro del tomate
        cerrar = (dxy < self.cfg.auto_dxy) & (dz > self.cfg.auto_dz_min) & (dz < self.cfg.auto_dz_max)
        if self.cfg.auto_incl_max_deg > 0.0:  # 2-dic (opcion C): no dispara el cierre si la pinza esta mas inclinada que el maximo
            from xarm6_tasks.recompensas_pinza3 import pinza_hacia_abajo  # import local: evita importacion circular
            eje = tuple(self._env.cfg.rewards.pinza_vertical.params["eje_local"])  # mismo eje que la recompensa
            cos_i = pinza_hacia_abajo(self._env, eje_local=eje, potencia=1.0)
            incl = torch.rad2deg(torch.acos(cos_i.clamp(0.0, 1.0)))
            cerrar = cerrar & (incl < self.cfg.auto_incl_max_deg)
        perdido = (torch.linalg.norm(d, dim=1) > self.cfg.auto_reabre) & (self._gracia == 0)
        self._gracia = torch.clamp(self._gracia - 1, min=0)
        self._cerrada = (self._cerrada | cerrar) & ~perdido
        return self._cerrada

    def apply_actions(self):
        pos_placa = self._asset.data.joint_pos.torch[:, self._id_placa]
        dedo = torch.clamp(-self.cfg.ganancia * pos_placa, self.cfg.dedo_min, self.cfg.dedo_max)
        objetivo = torch.cat([self._placa_cmd[:, None], dedo[:, None].expand(-1, self._n_dedos)], dim=1)
        self._processed_actions = objetivo
        self._asset.set_joint_position_target_index(target=objetivo, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._raw_actions[env_ids] = 0.0
        self._placa_obj[env_ids] = float(self.cfg.placa_abre)
        self._placa_cmd[env_ids] = float(self.cfg.placa_abre)
        self._cerrada[env_ids] = False
        m = getattr(self._env, "_l4_cerrada", None)  # L4: el evento pidio empezar agarrado
        if m is not None:
            ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else torch.as_tensor(env_ids, device=self.device)
            pon = ids[m[ids]]
            self._cerrada[pon] = True
            self._placa_obj[pon] = float(self.cfg.placa_cierra)
            self._placa_cmd[pon] = float(self.cfg.placa_cierra)
            self._gracia[pon] = 2
            m[ids] = False


@configclass
class AcoplePinza3Cfg(ActionTermCfg):
    """Configuracion de la accion de la pinza v2 (valores del USD v2 y de los scripts verificados)."""

    class_type: type[ActionTerm] = AcoplePinza3
    placa_joint: str = "placa_joint"
    dedo_joints: tuple = ("dedo1_joint", "dedo2_joint", "dedo3_joint")
    placa_abre: float = -0.025  # m
    placa_cierra: float = 0.020  # m
    ganancia: float = 22.79  # rad de dedo por m de placa (theta = -ganancia * desplazamiento real)
    dedo_min: float = -0.456  # rad
    dedo_max: float = 0.570  # rad
    # B1 (17-nov): cierre automatico como andamio; False = la politica decide (B2 / comportamiento original)
    auto_cierre: bool = False
    auto_dxy: float = 0.015  # m, desfase horizontal maximo punta-tomate (guionizado: 0,003)
    auto_dz_min: float = 0.0  # m, punta al menos a la altura del centro del tomate
    auto_dz_max: float = 0.03  # m (guionizado: punta 0,016-0,018 bajo el centro)
    auto_reabre: float = 0.05  # m, si el tomate se aleja mas, se reabre (perdido)
    auto_incl_max_deg: float = 0.0  # 2-dic (opcion C): > 0 = el cierre automatico exige inclinacion < este valor (grados desde la vertical); 0 = desactivado
    pestillo_politica: bool = False  # 17-dic: si True (y sin auto_cierre), una orden de cerrar de la politica queda latcheada hasta el reinicio
    placa_vel_max: float = 0.0  # 17-dic: m/s, velocidad maxima del objetivo de la placa (0 = apagado = salto instantaneo)
    pestillo_dist_max: float = 0.0  # 18-dic: m; > 0 = el pestillo solo engancha si la punta esta a menos de esta distancia 3D del centro del tomate; 0 = sin compuerta
    object_name: str = "object"
    ee_frame_name: str = "ee_frame"
