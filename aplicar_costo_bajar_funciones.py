"""8-dic (b): anade bajar_sin_alinear_antes_agarre a recompensas_pinza3.py. Idempotente; respaldo .pre_costo_bajar."""
import os, shutil, sys
F = os.path.expanduser("~/xarm6_lab/xarm6_tasks/recompensas_pinza3.py")
txt = open(F).read()
if "def bajar_sin_alinear_antes_agarre" in txt:
    print("ya existe; no se cambia")
    sys.exit(0)
bk = F + ".pre_costo_bajar"
if not os.path.exists(bk):
    shutil.copy(F, bk)
nuevo = '''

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
'''
open(F, "w").write(txt.rstrip("\n") + "\n" + nuevo)
print("anadida la funcion; respaldo:", bk)
