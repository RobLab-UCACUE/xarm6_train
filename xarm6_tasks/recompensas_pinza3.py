"""Recompensas propias del entorno Xarm6-Pinza3-Tomate-v0."""
from __future__ import annotations

import torch

from isaaclab.managers import SceneEntityCfg

from isaaclab_tasks.manager_based.manipulation.lift import mdp

PLACA_ABRE, PLACA_CIERRA = -0.025, 0.020  # m; mismos valores que AcoplePinza3Cfg


def _tensor(x):
    """En esta version los datos pueden venir envueltos (.torch), como joint_pos en acciones_pinza3."""
    return x.torch if hasattr(x, "torch") else x


def cierre_cerca_tomate(
    env,
    std: float = 0.05,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Premia cerrar la pinza SOLO cuando la punta esta cerca del tomate.

    recompensa = cierre (0 abierta .. 1 cerrada) * cercania (1 - tanh(distancia/std)).
    Cerrar lejos del tomate no da nada, asi que no se aprende a cerrar sin mas.
    """
    robot = env.scene[robot_cfg.name]
    ids, _ = robot.find_joints("placa_joint")
    placa = _tensor(robot.data.joint_pos)[:, ids[0]]
    cierre = torch.clamp((placa - PLACA_ABRE) / (PLACA_CIERRA - PLACA_ABRE), 0.0, 1.0)
    cercania = mdp.object_ee_distance(env, std, object_cfg, ee_frame_cfg)
    return cierre * cercania


# ---------------- etapa 1b (17-nov) ----------------
from isaaclab.utils.math import quat_apply  # cuaternion (x, y, z, w), verificado en math.py


def _dist_ee_tomate(env, object_cfg, ee_frame_cfg):
    """Distancia (m) punta-tomate, misma formula que mdp.object_ee_distance pero sin tanh."""
    obj = env.scene[object_cfg.name]
    ee = env.scene[ee_frame_cfg.name]
    return torch.linalg.norm(_tensor(obj.data.root_pos_w) - _tensor(ee.data.target_pos_w)[..., 0, :], dim=1)


def _cierre(env, robot_cfg):
    """0 placa abierta .. 1 cerrada (igual que en cierre_cerca_tomate)."""
    robot = env.scene[robot_cfg.name]
    ids, _ = robot.find_joints("placa_joint")
    placa = _tensor(robot.data.joint_pos)[:, ids[0]]
    return torch.clamp((placa - PLACA_ABRE) / (PLACA_CIERRA - PLACA_ABRE), 0.0, 1.0)


# ---------------- 15-dic alturas (XARM_ALTURAS): umbrales relativos al reposo de cada tomate ----------------
def _zrep(env, z_default):
    """z de reposo del tomate de cada entorno: la que guarda reset_tomate_anillo con XARM_ALTURAS=1 (env._z0_tomate) o, si no existe, la fija de siempre."""
    z0 = getattr(env, "_z0_tomate", None)
    return z_default if z0 is None else z0


def _umbral(env, minimal_height):
    """Umbral absoluto -> relativo al reposo de cada tomate, con el mismo desfase que sobre la banda (minimal_height - z de reposo en la banda)."""
    z0 = getattr(env, "_z0_tomate", None)
    return minimal_height if z0 is None else z0 + (minimal_height - env._z_banda_ref)


def levantado_en_pinza(
    env,
    minimal_height: float,
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """1 solo si el tomate esta alto Y cerca de la punta Y la placa cerrada. Un tomate despedido no cobra."""
    z = _tensor(env.scene[object_cfg.name].data.root_pos_w)[:, 2]
    ok = (z > _umbral(env, minimal_height)) & (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist) & (_cierre(env, robot_cfg) > cierre_min)
    return ok.float()


def pinza_hacia_abajo(
    env,
    eje_local: tuple = (0.0, 0.0, 1.0),
    potencia: float = 1.0,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """0..1: cuanto apunta el eje local de la pinza hacia -z del mundo (1 = vertical hacia abajo)."""
    q = _tensor(env.scene[ee_frame_cfg.name].data.target_quat_w)[..., 0, :]  # (N, 4) xyzw
    v = torch.tensor(eje_local, dtype=q.dtype, device=q.device).expand(q.shape[0], 3)
    return torch.clamp(-quat_apply(q, v)[:, 2], 0.0, 1.0) ** potencia  # 17-nov: cos^potencia


def tomate_rueda(
    env,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Rapidez horizontal (m/s) del tomate mientras NO esta levantado; usar con peso negativo."""
    obj = env.scene[object_cfg.name]
    vxy = torch.linalg.norm(_tensor(obj.data.root_lin_vel_w)[:, :2], dim=1)
    z = _tensor(obj.data.root_pos_w)[:, 2]
    return torch.where(z < _umbral(env, minimal_height), vxy, torch.zeros_like(vxy))


# ---------------- etapa 1c (17-nov) ----------------
def cierre_en_tomate(
    env,
    max_dist: float = 0.03,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Cierre (0..1) SOLO si la punta esta a menos de max_dist del tomate; cerrar flotando cerca no cobra."""
    cerca = (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist).float()
    return _cierre(env, robot_cfg) * cerca


def cierre_lejos(
    env,
    min_dist: float = 0.06,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Cierre (0..1) cuando la punta esta LEJOS del tomate; usar con peso negativo (acercarse abierta)."""
    lejos = (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) > min_dist).float()
    return _cierre(env, robot_cfg) * lejos


def altura_en_pinza(
    env,
    z_reposo: float,
    levante: float,
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """0..1 gradual: cuanto ha subido el tomate (0 en reposo, 1 a +levante) SOLO si esta en la pinza cerrada."""
    z = _tensor(env.scene[object_cfg.name].data.root_pos_w)[:, 2]
    en_pinza = (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist) & (_cierre(env, robot_cfg) > cierre_min)
    return torch.clamp((z - _zrep(env, z_reposo)) / levante, 0.0, 1.0) * en_pinza.float()


# ---------------- B1+ (17-nov) ----------------
def pre_agarre(
    env,
    dz_obj: float = 0.017,
    std_xy: float = 0.015,
    std_z: float = 0.015,
    eje_local: tuple = (0.0, 0.0, 1.0),
    potencia: float = 0.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """0..1: punta alineada en horizontal con el tomate Y a dz_obj bajo su centro (pose de agarre del guionizado)."""
    d = _tensor(env.scene[object_cfg.name].data.root_pos_w) - _tensor(env.scene[ee_frame_cfg.name].data.target_pos_w)[..., 0, :]
    dxy = torch.linalg.norm(d[:, :2], dim=1)
    ez = torch.abs(d[:, 2] - dz_obj)
    r = (1 - torch.tanh(dxy / std_xy)) * (1 - torch.tanh(ez / std_z))
    if potencia > 0:  # 17-nov: solo paga si la pinza esta vertical
        r = r * pinza_hacia_abajo(env, eje_local=eje_local, potencia=potencia, ee_frame_cfg=ee_frame_cfg)
    return r


def ee_a_punto_agarre(
    env,
    std: float = 0.1,
    dz_obj: float = 0.017,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """19-nov: como object_ee_distance (1 - tanh(d/std)), pero d se mide al PUNTO DE AGARRE
    (dz_obj bajo el centro del tomate, igual que pre_agarre), no al centro."""
    objetivo = _tensor(env.scene[object_cfg.name].data.root_pos_w).clone()
    objetivo[:, 2] -= dz_obj
    d = torch.linalg.norm(objetivo - _tensor(env.scene[ee_frame_cfg.name].data.target_pos_w)[..., 0, :], dim=1)
    return 1 - torch.tanh(d / std)


# ---------------- 23-nov: camino de muneca medido con la accion ----------------
def accion_muneca_l1(env, cols=(3, 5)) -> torch.Tensor:
    """Suma |accion| de joint4 y joint6 (columnas 3 y 5; verificado con pruebas forzadas).

    Con accion relativa, 1 unidad ~ 0.029 rad por paso, asi que esto es proporcional
    al camino recorrido. Se usa en vez de joint_vel, que subestima ~30-50x este movimiento.
    """
    a = _tensor(env.action_manager.action)
    return torch.sum(torch.abs(a[:, list(cols)]), dim=1)


def accion_muneca_golpe_l2(env, cols=(3, 5)) -> torch.Tensor:
    """Suma (a_t - a_{t-1})^2 de joint4 y joint6: castiga cambios bruscos de la orden (el 'golpe'),
    no el giro lento. Con accion relativa la accion es velocidad, asi que esto es aceleracion."""
    a = _tensor(env.action_manager.action)[:, list(cols)]
    p = _tensor(env.action_manager.prev_action)[:, list(cols)]
    return torch.sum(torch.square(a - p), dim=1)


def accion_muneca_en_pinza(
    env,
    cols=(3, 5),
    max_dist: float = 0.04,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Camino de joint4+joint6 (sum |accion|) SOLO mientras el tomate va sujeto:
    placa cerrada (0..1) y punta a menos de max_dist del tomate. La aproximacion queda libre."""
    a = _tensor(env.action_manager.action)[:, list(cols)]
    cerca = (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist).float()
    return torch.sum(torch.abs(a), dim=1) * _cierre(env, robot_cfg) * cerca


def accion_muneca_en_ascenso(
    env,
    z_reposo: float,
    levante: float,
    cols=(3, 5),
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Camino de joint4+joint6 (sum |accion|) ponderado por cuanto ha subido el tomate sujeto
    (altura_en_pinza: 0 en reposo .. 1 a +levante). El giro del agarre casi no cuesta; seguir girando
    mientras sube, si."""
    a = _tensor(env.action_manager.action)[:, list(cols)]
    f = altura_en_pinza(env, z_reposo, levante, max_dist, cierre_min, object_cfg, ee_frame_cfg, robot_cfg)
    return torch.sum(torch.abs(a), dim=1) * f


# ---------------- 27-nov: precio a joint5 solo con el tomate ya levantado ----------------
def accion_joint5_levantado(
    env,
    z_reposo: float,
    h_ini: float = 0.07,
    h_fin: float = 0.09,
    cols=(4,),
    max_dist: float = 0.04,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Camino de joint5 (sum |accion|) con el tomate sujeto Y ya levantado: factor 0 hasta +h_ini sobre z_reposo,
    lineal hasta 1 en +h_fin. Deja libre el giro util de joint5 (pasos 20-50) y cobra el vaiven posterior."""
    z = _tensor(env.scene[object_cfg.name].data.root_pos_w)[:, 2]
    f = torch.clamp((z - _zrep(env, z_reposo) - h_ini) / (h_fin - h_ini), 0.0, 1.0)
    base = accion_muneca_en_pinza(env, cols=cols, max_dist=max_dist, object_cfg=object_cfg,
                                  ee_frame_cfg=ee_frame_cfg, robot_cfg=robot_cfg)
    return base * f


# ---------------- 1-dic: costo por AUMENTO de inclinacion desde el cierre ----------------
def aumento_inclinacion_sujeto(
    env,
    eje_local: tuple = (0.0, 0.0, 1.0),
    tol_deg: float = 3.0,
    ancho_deg: float = 10.0,
    tope: float = 3.0,
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Con el tomate sujeto (punta < max_dist y placa cerrada): cuanto AUMENTO la inclinacion respecto a la del
    primer paso sujeto. 0 hasta +tol_deg, lineal hasta 1 en +tol_deg+ancho_deg, con tope. Usar con peso negativo.
    No mira el giro neto (yaw) ni penaliza volver a la vertical. La referencia se guarda en env._incl_ref_cierre."""
    cos = pinza_hacia_abajo(env, eje_local=eje_local, potencia=1.0, ee_frame_cfg=ee_frame_cfg)
    incl = torch.rad2deg(torch.acos(torch.clamp(cos, 0.0, 1.0)))
    sujeto = (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist) & (_cierre(env, robot_cfg) > cierre_min)
    ref = getattr(env, "_incl_ref_cierre", None)
    if ref is None or ref.shape != incl.shape:
        ref = torch.full_like(incl, float("nan"))
    if hasattr(env, "episode_length_buf"):  # seguro: borra la referencia al empezar el episodio
        ref = torch.where(env.episode_length_buf <= 1, torch.full_like(ref, float("nan")), ref)
    ref = torch.where(sujeto, torch.where(torch.isnan(ref), incl, ref), torch.full_like(ref, float("nan")))
    env._incl_ref_cierre = ref
    base = torch.where(sujeto, ref, incl)
    exceso = torch.clamp(incl - base - tol_deg, min=0.0)
    return torch.clamp(exceso / ancho_deg, max=tope) * sujeto.float()


def descenso_sujeto(
    env,
    tol: float = 0.02,
    ancho: float = 0.03,
    tope: float = 3.0,
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """2-dic (D). Con el tomate sujeto (punta < max_dist y placa cerrada): cuanto BAJO el tomate desde la altura
    maxima alcanzada desde que quedo sujeto. 0 hasta -tol (m), lineal hasta 1 en -(tol+ancho), con tope.
    Subir nunca cuesta. Usar con peso negativo. La referencia (z maxima) se guarda en env._z_max_sujeto y se
    borra al empezar el episodio o al perder el agarre."""
    z = _tensor(env.scene[object_cfg.name].data.root_pos_w)[:, 2]
    sujeto = (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist) & (_cierre(env, robot_cfg) > cierre_min)
    ref = getattr(env, "_z_max_sujeto", None)
    if ref is None or ref.shape != z.shape:
        ref = torch.full_like(z, float("nan"))
    if hasattr(env, "episode_length_buf"):
        ref = torch.where(env.episode_length_buf <= 1, torch.full_like(ref, float("nan")), ref)
    nuevo = torch.where(torch.isnan(ref), z, torch.maximum(ref, z))
    ref = torch.where(sujeto, nuevo, torch.full_like(ref, float("nan")))
    env._z_max_sujeto = ref
    zmax = torch.where(sujeto, ref, z)
    exceso = torch.clamp(zmax - z - tol, min=0.0)
    return torch.clamp(exceso / ancho, max=tope) * sujeto.float()


# ---------------------------------------------------------------------------------------------------------------
# 4-dic: pareja "no empujes el tomate antes de agarrarlo" + "alinea la punta con el tomate (lado y)".
# Ambos terminos solo actuan ANTES del primer agarre del episodio (marca que se queda hasta el reset).
# Referencia: xy inicial del tomate, capturada en el primer paso tras el reset (episode_length_buf <= 1).
# Cada termino lleva su propio estado (prefijo) para no depender del orden de llamada.
# ---------------------------------------------------------------------------------------------------------------
def _pareja_estado(env, pref, object_cfg, ee_frame_cfg, robot_cfg, max_dist, cierre_min):
    """Devuelve (xy_tomate, xy_inicial, antes). antes = True mientras no haya habido ningun paso sujeto."""
    obj_xy = _tensor(env.scene[object_cfg.name].data.root_pos_w)[:, :2]
    sujeto = (_dist_ee_tomate(env, object_cfg, ee_frame_cfg) < max_dist) & (_cierre(env, robot_cfg) > cierre_min)
    xy0 = getattr(env, pref + "_xy0", None)
    ya = getattr(env, pref + "_ya", None)
    if xy0 is None or ya is None or xy0.shape != obj_xy.shape:
        xy0 = obj_xy.clone()
        ya = torch.zeros(obj_xy.shape[0], dtype=torch.bool, device=obj_xy.device)
    if hasattr(env, "episode_length_buf"):
        reset = env.episode_length_buf <= 1
        xy0 = torch.where(reset.unsqueeze(1), obj_xy, xy0)
        ya = torch.where(reset, torch.zeros_like(ya), ya)
    ya = ya | sujeto
    setattr(env, pref + "_xy0", xy0)
    setattr(env, pref + "_ya", ya)
    return obj_xy, xy0, ~ya


def desplazamiento_antes_agarre(
    env,
    tol: float = 0.005,
    ancho: float = 0.02,
    tope: float = 3.0,
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Antes del primer agarre: cuanto se ha movido el tomate (xy, m) respecto a su posicion inicial.
    0 hasta tol, lineal hasta 1 en tol+ancho, con tope. Usar con peso negativo."""
    obj_xy, xy0, antes = _pareja_estado(env, "_pe_costo", object_cfg, ee_frame_cfg, robot_cfg, max_dist, cierre_min)
    d = torch.linalg.norm(obj_xy - xy0, dim=1)
    return torch.clamp(torch.clamp(d - tol, min=0.0) / ancho, max=tope) * antes.float()


def alineacion_lateral_antes_agarre(
    env,
    sigma: float = 0.025,
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Antes del primer agarre: 1 - tanh(|y_punta - y_inicial_del_tomate| / sigma). Usa la y INICIAL del tomate
    (no la actual), asi empujar el tomate no cobra premio. Usar con peso positivo."""
    _, xy0, antes = _pareja_estado(env, "_pe_premio", object_cfg, ee_frame_cfg, robot_cfg, max_dist, cierre_min)
    tip_y = _tensor(env.scene[ee_frame_cfg.name].data.target_pos_w)[..., 0, :][:, 1]
    return (1.0 - torch.tanh(torch.abs(tip_y - xy0[:, 1]) / sigma)) * antes.float()


def bajar_sin_alinear_antes_agarre(
    env,
    tol: float = 0.01,
    ancho: float = 0.02,
    tope: float = 3.0,
    h_ref: float = 0.05,
    banda: float = 0.03,
    max_dist: float = 0.04,
    cierre_min: float = 0.5,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """8-dic (b): antes del primer agarre, costo por tener la punta abajo (cerca del centro del tomate) sin estar alineada
    lateralmente. s(h) = clamp((h_ref - h) / banda, 0, 1), h = z_punta - z_centro_tomate; error = |y_punta - y_inicial_tomate|
    (la y inicial, asi empujar el tomate no cambia el costo). costo = s * min(max(0, error - tol) / ancho, tope). Peso negativo."""
    _, xy0, antes = _pareja_estado(env, "_pe_bajar", object_cfg, ee_frame_cfg, robot_cfg, max_dist, cierre_min)
    tip = _tensor(env.scene[ee_frame_cfg.name].data.target_pos_w)[..., 0, :]
    tom_z = _tensor(env.scene[object_cfg.name].data.root_pos_w)[:, 2]
    h = tip[:, 2] - tom_z
    s = torch.clamp((h_ref - h) / banda, min=0.0, max=1.0)
    ey = torch.abs(tip[:, 1] - xy0[:, 1])
    return torch.clamp(torch.clamp(ey - tol, min=0.0) / ancho, max=tope) * s * antes.float()


# ---------------- 15-dic alturas (XARM_ALTURAS): terminacion por caida relativa ----------------
def tomate_cayo(env, minimum_height: float, caida_rel: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """Con alturas variables: z < reposo de ese tomate - caida_rel. Sin ellas (no hay env._z0_tomate): z < minimum_height, igual que root_height_below_minimum."""
    z = _tensor(env.scene[asset_cfg.name].data.root_pos_w)[:, 2]
    z0 = getattr(env, "_z0_tomate", None)
    return z < (minimum_height if z0 is None else z0 - caida_rel)
