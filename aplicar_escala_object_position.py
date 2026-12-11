#!/usr/bin/env python3
"""2-dic (A): pone scale=<factor> en la observacion object_position del cfg (self.observations.policy.object_position.scale).
Uso: python3 aplicar_escala_object_position.py <factor>   (1 = quitar la linea, vuelve al estado original)
Copia: lift_pinza3_cfg.py.pre_escala_obs (solo la primera vez). Idempotente. Los checkpoints entrenados con factor f
solo valen con el mismo f en el cfg."""
import difflib, os, py_compile, shutil, sys

if len(sys.argv) != 2:
    sys.exit("Uso: aplicar_escala_object_position.py <factor>")
f = float(sys.argv[1])
p = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
src = open(p).read()
lineas = src.splitlines(keepends=True)
if not os.path.exists(p + ".pre_escala_obs"):
    shutil.copy2(p, p + ".pre_escala_obs")
MARCA = "# 2-dic (A)"
idx_a = [i for i, l in enumerate(lineas) if "self.observations.policy.object_position.scale" in l and MARCA in l]
nueva = "        self.observations.policy.object_position.scale = %r  # 2-dic (A): amplifica la posicion del tomate (m) que ve la politica; checkpoints entrenados con f solo valen con el mismo f\n" % f
if f == 1.0:
    for i in reversed(idx_a):
        del lineas[i]
elif idx_a:
    lineas[idx_a[0]] = nueva
else:
    ancla = [i for i, l in enumerate(lineas) if "self.rewards.descenso_sujeto = RewTerm" in l]
    if len(ancla) != 1:
        ancla = [i for i, l in enumerate(lineas) if "self.rewards.aumento_incl = RewTerm" in l]
    if len(ancla) != 1:
        sys.exit("ERROR: no encuentro la linea ancla (descenso_sujeto / aumento_incl) una sola vez. No se modifico nada.")
    lineas.insert(ancla[0] + 1, nueva)
out = "".join(lineas)
open(p, "w").write(out)
print("--- diff lift_pinza3_cfg.py ---")
for l in difflib.unified_diff(src.splitlines(), out.splitlines(), "antes", "despues", lineterm="", n=0):
    print(l)
py_compile.compile(p, doraise=True)
print("OK compila. factor =", f)
