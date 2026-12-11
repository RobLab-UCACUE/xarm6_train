#!/usr/bin/env python3
"""Anade el costo suave 'descenso_sujeto' (2-dic, experimento D).
Uso: python3 aplicar_costo_descenso.py [peso=-3.0] [tol_m=0.02] [ancho_m=0.03] [tope=3.0]
- Funcion nueva al final de recompensas_pinza3.py (solo si no existe). Copia: .pre_descenso
- Linea RewTerm en lift_pinza3_cfg.py justo despues de aumento_incl (si existe, se reemplaza). Copia: .pre_descenso
- Para desactivar: peso 0.0
"""
import sys, os, re, difflib, py_compile, shutil

peso = float(sys.argv[1]) if len(sys.argv) > 1 else -3.0
tol = float(sys.argv[2]) if len(sys.argv) > 2 else 0.02
ancho = float(sys.argv[3]) if len(sys.argv) > 3 else 0.03
tope = float(sys.argv[4]) if len(sys.argv) > 4 else 3.0

base = os.path.expanduser("~/xarm6_lab/xarm6_tasks")
f_rec = os.path.join(base, "recompensas_pinza3.py")
f_cfg = os.path.join(base, "lift_pinza3_cfg.py")

FUNC = '''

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
'''

def leer(p):
    with open(p) as f:
        return f.read()

def escribir(p, s):
    with open(p, "w") as f:
        f.write(s)

rec0 = leer(f_rec)
cfg0 = leer(f_cfg)

# copias de respaldo (solo la primera vez, para no pisar el original)
for p in (f_rec, f_cfg):
    if not os.path.exists(p + ".pre_descenso"):
        shutil.copy2(p, p + ".pre_descenso")

# 1) funcion
if "def descenso_sujeto(" in rec0:
    rec1 = rec0
    print("funcion descenso_sujeto ya existe: no se toca recompensas_pinza3.py")
else:
    rec1 = rec0.rstrip("\n") + "\n" + FUNC

# 2) linea en el cfg
linea_new = ('        self.rewards.descenso_sujeto = RewTerm(func=descenso_sujeto, weight=%r, params={"tol": %r, "ancho": %r, "tope": %r})'
             '  # 2-dic (D): costo suave por bajar el tomate desde su altura maxima mientras esta sujeto\n') % (peso, tol, ancho, tope)
lineas = cfg0.splitlines(keepends=True)
idx_d = [i for i, l in enumerate(lineas) if "self.rewards.descenso_sujeto" in l]
if idx_d:
    lineas[idx_d[0]] = linea_new
else:
    idx_a = [i for i, l in enumerate(lineas) if "self.rewards.aumento_incl = RewTerm" in l]
    if len(idx_a) != 1:
        sys.exit("ERROR: no encuentro exactamente 1 linea de aumento_incl en el cfg (%d). No se modifico nada." % len(idx_a))
    imp = "        from xarm6_tasks.recompensas_pinza3 import descenso_sujeto  # 2-dic (D)\n"
    lineas[idx_a[0] + 1:idx_a[0] + 1] = [imp, linea_new]
cfg1 = "".join(lineas)

escribir(f_rec, rec1)
escribir(f_cfg, cfg1)

for nombre, a, b in (("recompensas_pinza3.py", rec0, rec1), ("lift_pinza3_cfg.py", cfg0, cfg1)):
    print("--- diff %s ---" % nombre)
    for l in difflib.unified_diff(a.splitlines(), b.splitlines(), "antes", "despues", lineterm="", n=0):
        print(l)

try:
    py_compile.compile(f_rec, doraise=True)
    py_compile.compile(f_cfg, doraise=True)
    print("\nOK compilan ambos. D: peso=%r tol=%r ancho=%r tope=%r" % (peso, tol, ancho, tope))
except py_compile.PyCompileError as e:
    print("\nERROR de compilacion:", e)
    print("Restaurar: cp %s.pre_descenso %s ; cp %s.pre_descenso %s" % (f_rec, f_rec, f_cfg, f_cfg))
    sys.exit(1)
