"""4-dic. Anade al final de recompensas_pinza3.py las dos funciones de la pareja (costo de empuje + premio de
alineacion lateral). Idempotente: si ya estan, no hace nada. Hace backup .pre_pareja la primera vez."""
import os
import py_compile
import shutil

RUTA = os.path.expanduser("~/xarm6_lab/xarm6_tasks/recompensas_pinza3.py")
MARCA = "def desplazamiento_antes_agarre"

CODIGO = r'''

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
'''

with open(RUTA) as f:
    texto = f.read()
if MARCA in texto:
    print("[pareja] las funciones ya estaban; no hago nada")
else:
    if not os.path.exists(RUTA + ".pre_pareja"):
        shutil.copy(RUTA, RUTA + ".pre_pareja")
        print("[pareja] backup:", RUTA + ".pre_pareja")
    with open(RUTA, "a") as f:
        f.write(CODIGO)
    print("[pareja] funciones anadidas al final de", RUTA)
py_compile.compile(RUTA, doraise=True)
print("[pareja] compila OK")
