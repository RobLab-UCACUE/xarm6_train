#!/usr/bin/env python3
"""9-dic: error opcional de posicion del tomate en las observaciones (vibracion y desfase fijo).
Variables de entorno (cm, sigma gaussiano por eje; por defecto 0 = sin cambio):
  XARM_ERR_VIB_CM   nuevo sorteo en cada paso
  XARM_ERR_BIAS_CM  sorteado una vez por episodio
El mismo error se suma a object_position y a objeto_menos_punta (mismo paso, mismo valor)."""
import ast
import os
import shutil
import sys

TAREAS = os.path.expanduser("~/xarm6_lab/xarm6_tasks")
OBS = os.path.join(TAREAS, "observaciones_pinza3.py")
CFG = os.path.join(TAREAS, "lift_pinza3_cfg.py")

obs = open(OBS).read()
cfg = open(CFG).read()
if "_error_tomate" in obs or "object_position_con_error" in cfg:
    print("Ya aplicado: no se cambia nada")
    sys.exit(0)

# comprobaciones previas: si algo no coincide, no se toca nada
assert obs.count("import torch\n") == 1, "import torch no es unico"
assert obs.count("    return objetivo_b - punta_b\n") == 1, "return de objeto_menos_punta no es unico"
LINEA_CFG = "self.observations.policy.object_position.scale = 10.0"
assert cfg.count(LINEA_CFG) == 1, "la linea de scale de object_position no es unica"

BLOQUE = '''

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
'''

nuevo_obs = obs.replace("import torch\n", "import os\n\nimport torch\n", 1)
nuevo_obs = nuevo_obs.replace(
    "    return objetivo_b - punta_b\n",
    "    objetivo_b = objetivo_b + _error_tomate(env, objetivo_b)  # 9-dic: error opcional (cero por defecto)\n"
    "    return objetivo_b - punta_b\n", 1)
nuevo_obs = nuevo_obs.rstrip("\n") + "\n" + BLOQUE

lineas = cfg.split("\n")
idx = [i for i, l in enumerate(lineas) if LINEA_CFG in l]
assert len(idx) == 1
sangria = lineas[idx[0]][: len(lineas[idx[0]]) - len(lineas[idx[0]].lstrip())]
lineas.insert(idx[0] + 1, sangria + "from xarm6_tasks.observaciones_pinza3 import object_position_con_error  # 9-dic")
lineas.insert(idx[0] + 2, sangria + "self.observations.policy.object_position.func = object_position_con_error  # 9-dic: igual que la funcion base; suma error de posicion solo si XARM_ERR_*_CM > 0 (evaluacion)")
nuevo_cfg = "\n".join(lineas)

for ruta in (OBS, CFG):
    if not os.path.exists(ruta + ".pre_error_pos"):
        shutil.copy2(ruta, ruta + ".pre_error_pos")
open(OBS, "w").write(nuevo_obs)
open(CFG, "w").write(nuevo_cfg)
try:
    ast.parse(open(OBS).read())
    ast.parse(open(CFG).read())
except SyntaxError as e:
    for ruta in (OBS, CFG):
        shutil.copy2(ruta + ".pre_error_pos", ruta)
    print("Error de sintaxis, restaurados los backups:", e)
    sys.exit(1)
print("Aplicado. Backups: .pre_error_pos en observaciones_pinza3.py y lift_pinza3_cfg.py")
