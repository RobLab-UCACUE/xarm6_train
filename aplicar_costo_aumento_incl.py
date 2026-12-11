"""1-dic: agrega el costo por aumento de inclinacion desde el cierre (recompensa + RewTerm en el cfg)."""
import os, shutil, ast, sys

D = os.path.expanduser("~/xarm6_lab/xarm6_tasks")
REC, CFG = f"{D}/recompensas_pinza3.py", f"{D}/lift_pinza3_cfg.py"
SUF = ".pre_aumento_incl"

# ---- valores provisionales (decide el usuario) ----
PESO = -5.0
TOL_DEG = 3.0
ANCHO_DEG = 10.0
TOPE = 3.0

FUNC = '''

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
'''

for f in (REC, CFG):
    if os.path.exists(f + SUF):
        sys.exit(f"ABORTO: ya existe {f + SUF}; el parche ya se aplico (o hay que revisarlo a mano).")

rec = open(REC).read()
cfg = open(CFG).read()
if "def aumento_inclinacion_sujeto" in rec or "aumento_incl" in cfg:
    sys.exit("ABORTO: el parche ya esta presente.")

lineas = cfg.splitlines()
idx = [i for i, l in enumerate(lineas) if "self.rewards.muneca_joint5 = RewTerm(" in l]
if len(idx) != 1:
    sys.exit(f"ABORTO: se esperaba 1 linea de muneca_joint5 en el cfg y hay {len(idx)}.")
imp = [l.strip() for l in lineas if "recompensas_pinza3" in l]
if any(l.startswith("from .recompensas_pinza3") for l in imp):
    mod = ".recompensas_pinza3"
elif any(l.startswith("from xarm6_tasks.recompensas_pinza3") for l in imp):
    mod = "xarm6_tasks.recompensas_pinza3"
else:
    print("ABORTO: no reconozco como el cfg importa recompensas_pinza3. Lineas encontradas:")
    for l in imp:
        print("   ", l)
    sys.exit(1)

i = idx[0]
ind = lineas[i][: len(lineas[i]) - len(lineas[i].lstrip())]
nuevas = [
    f"{ind}from {mod} import aumento_inclinacion_sujeto  # 1-dic",
    f'{ind}self.rewards.aumento_incl = RewTerm(func=aumento_inclinacion_sujeto, weight={PESO}, '
    f'params={{"eje_local": EJE_PINZA, "tol_deg": {TOL_DEG}, "ancho_deg": {ANCHO_DEG}, "tope": {TOPE}}})  '
    f'# 1-dic: costo por aumento de inclinacion desde el cierre (tomate sujeto)',
]
lineas[i + 1:i + 1] = nuevas

shutil.copy2(REC, REC + SUF)
shutil.copy2(CFG, CFG + SUF)
open(REC, "w").write(rec.rstrip("\n") + "\n" + FUNC)
open(CFG, "w").write("\n".join(lineas) + "\n")

try:
    ast.parse(open(REC).read())
    ast.parse(open(CFG).read())
except SyntaxError as e:
    shutil.copy2(REC + SUF, REC)
    shutil.copy2(CFG + SUF, CFG)
    sys.exit(f"ABORTO: error de sintaxis ({e}); archivos restaurados.")

print("OK: sintaxis valida en ambos archivos (no se ha ejecutado el entorno).")
print("Import usado en el cfg:", mod)
print("Lineas insertadas en el cfg:")
for l in nuevas:
    print("   ", l)
print("Copias:", REC + SUF, "y", CFG + SUF)
