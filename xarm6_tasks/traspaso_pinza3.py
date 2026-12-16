# -*- coding: utf-8 -*-
"""16-dic: traspaso de la politica 1 (agarrar y levantar) como FIN DE EPISODIO con exito.

Mismas 5 condiciones que diagnostico_traspaso.py, sobre una ventana de K pasos seguidos DENTRO del episodio:
  C1 tomate en la pinza: cierre>0.5, dxy(tomate-punta)<dxy, |ez|<dz
  C2 altura: z del tomate > z de reposo + altura
  C3 punta casi quieta: max del desplazamiento de la punta por paso en la ventana < v_ee (m/paso)
     (la velocidad del tomate NO se usa: igual que --v_tomate 10 del diagnostico)
  C4 pinza estable: rango de la placa < placa_var y rango de cada dedo < dedos_var
  C5 sin deslizamiento: rango de (tomate - punta) < desliz
TODOS los umbrales son PROVISIONALES (los que dieron 124/124 en model_13591 con v_ee=0.001).

Se calcula UNA vez por paso (cache por env.common_step_counter) y lo usan:
  - traspaso_listo  : terminacion (en la cfg con time_out=True, para que 'terminacion' (-10) no la castigue)
  - premio_traspaso : premio de una sola vez. Devuelve bandera/step_dt porque reward_manager multiplica por peso*dt,
                      asi el peso de la cfg es directamente el premio total.
Orden verificado en manager_based_rl_env.py: episode_length_buf += 1 (l.233), luego terminacion (l.236), luego recompensa (l.240).
"""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from xarm6_tasks.recompensas_pinza3 import _cierre, _tensor, _zrep

VENTANA = 10


@torch.no_grad()
def _bandera(env, dxy, dz, altura, v_ee, placa_var, dedos_var, desliz, z_reposo):
    K = VENTANA
    n, dev = env.num_envs, env.device
    c = getattr(env, "_traspaso", None)
    if c is None:
        robot = env.scene["robot"]
        ga = env.cfg.actions.gripper_action
        ip, _ = robot.find_joints([ga.placa_joint])
        idd, _ = robot.find_joints(list(ga.dedo_joints))
        c = dict(
            paso=-1, flag=torch.zeros(n, dtype=torch.bool, device=dev), ids_placa=ip[0], ids_dedos=idd,
            ee_prev=torch.zeros(n, 3, device=dev),
            ee_paso=torch.zeros(K, n, device=dev), rel=torch.zeros(K, n, 3, device=dev),
            placa=torch.zeros(K, n, device=dev), dedos=torch.zeros(K, n, len(idd), device=dev),
            i1=torch.zeros(K, n, dtype=torch.bool, device=dev), i2=torch.zeros(K, n, dtype=torch.bool, device=dev),
        )
        env._traspaso = c
    if c["paso"] == env.common_step_counter:
        return c["flag"]

    robot = env.scene["robot"]
    tp = _tensor(env.scene["object"].data.root_pos_w)[:, :3]
    ee = _tensor(env.scene["ee_frame"].data.target_pos_w)[:, 0, :]
    rel = tp - ee
    jp = _tensor(robot.data.joint_pos)

    # desplazamiento de la punta: 0 en el primer paso del episodio (ee_prev es del episodio anterior)
    d_ee = torch.linalg.norm(ee - c["ee_prev"], dim=-1)
    d_ee = torch.where(env.episode_length_buf <= 1, torch.zeros_like(d_ee), d_ee)
    c["ee_prev"] = ee.clone()

    lift = tp[:, 2] - _zrep(env, z_reposo)
    cierre = _cierre(env, SceneEntityCfg("robot"))
    i1 = (cierre > 0.5) & (torch.linalg.norm(rel[:, :2], dim=-1) < dxy) & (rel[:, 2].abs() < dz)
    i2 = lift > altura

    def empujar(buf, nuevo):
        buf[:-1] = buf[1:].clone()
        buf[-1] = nuevo

    empujar(c["ee_paso"], d_ee)
    empujar(c["rel"], rel)
    empujar(c["placa"], jp[:, c["ids_placa"]])
    empujar(c["dedos"], jp[:, c["ids_dedos"]])
    empujar(c["i1"], i1)
    empujar(c["i2"], i2)

    vee = c["ee_paso"].max(0).values
    rp = c["placa"].max(0).values - c["placa"].min(0).values
    rd = (c["dedos"].max(0).values - c["dedos"].min(0).values).max(-1).values
    dr = c["rel"].max(0).values - c["rel"].min(0).values
    des = torch.linalg.norm(dr, dim=-1)
    flag = (c["i1"].all(0) & c["i2"].all(0) & (vee < v_ee) & (rp < placa_var) & (rd < dedos_var) & (des < desliz)
            & (env.episode_length_buf >= K))
    c["flag"] = flag
    c["paso"] = env.common_step_counter
    return flag


def traspaso_listo(env, dxy: float = 0.03, dz: float = 0.05, altura: float = 0.08, v_ee: float = 0.001,
                   placa_var: float = 0.0005, dedos_var: float = 0.01, desliz: float = 0.005,
                   z_reposo: float = 0.122) -> torch.Tensor:
    """Terminacion: True (bool, (n,)) cuando se cumple el traspaso verificado."""
    return _bandera(env, dxy, dz, altura, v_ee, placa_var, dedos_var, desliz, z_reposo)


def premio_traspaso(env, dxy: float = 0.03, dz: float = 0.05, altura: float = 0.08, v_ee: float = 0.001,
                    placa_var: float = 0.0005, dedos_var: float = 0.01, desliz: float = 0.005,
                    z_reposo: float = 0.122) -> torch.Tensor:
    """Premio de una sola vez: bandera/step_dt (el peso de la cfg = premio total)."""
    return _bandera(env, dxy, dz, altura, v_ee, placa_var, dedos_var, desliz, z_reposo).float() / env.step_dt


@torch.no_grad()
def reabrir_pinza(env, umbral: float = 0.5) -> torch.Tensor:
    """16-dic: 1 (dividido por step_dt, como premio_traspaso: el peso de la cfg es el costo por evento) en el paso en que la
    pinza pasa de cerrada (cierre>umbral) a abierta. Se usa con peso negativo: costo por cada reapertura antes del traspaso
    (cierra-abre-cierra). El primer paso del episodio no cuenta (el estado previo es del episodio anterior)."""
    cerrada = _cierre(env, SceneEntityCfg("robot")) > umbral
    prev = getattr(env, "_reabrir_prev", None)
    if prev is None or prev.shape != cerrada.shape:
        prev = cerrada.clone()
    evento = prev & ~cerrada & (env.episode_length_buf > 1)
    env._reabrir_prev = cerrada.clone()
    return evento.float() / env.step_dt


def cambio_accion_pinza(env) -> torch.Tensor:
    """16-dic: (accion de la pinza - accion anterior)^2 (columna 6 de la accion; verificado: action_rate_l2 usa
    env.action_manager.action y .prev_action). Se usa con peso negativo: cada cambio brusco de la orden de la pinza cuesta,
    asi cerrar una vez es barato y cierra-abre-cierra repetido es caro. El primer paso del episodio no cuenta (prev_action=0)."""
    a = env.action_manager.action[:, 6]
    p = env.action_manager.prev_action[:, 6]
    return torch.square(a - p) * (env.episode_length_buf > 1).float()
