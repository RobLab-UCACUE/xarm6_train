"""8-dic (b): anade (o actualiza el peso de) rewards.bajar_sin_alinear en lift_pinza3_cfg.py. Uso: python3 aplicar_costo_bajar_cfg.py <peso>
Respaldo .pre_costo_bajar (cfg con la pareja activa y sin (b)). Idempotente."""
import os, shutil, sys
F = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
peso = float(sys.argv[1])
lines = open(F).read().split("\n")
bk = F + ".pre_costo_bajar"
if not os.path.exists(bk):
    shutil.copy(F, bk)
imp = "        from xarm6_tasks.recompensas_pinza3 import bajar_sin_alinear_antes_agarre  # 8-dic (b)"
nueva = ('        self.rewards.bajar_sin_alinear = RewTerm(func=bajar_sin_alinear_antes_agarre, weight=%s, '
         'params={"tol": 0.01, "ancho": 0.02, "tope": 3.0, "h_ref": 0.05, "banda": 0.03})  '
         '# 8-dic (b): costo por tener la punta abajo sin estar alineada (y) antes del primer agarre' % peso)
ex = [i for i, l in enumerate(lines) if "self.rewards.bajar_sin_alinear = RewTerm(" in l]
if ex:
    lines[ex[0]] = nueva
    print("peso actualizado a", peso)
else:
    idx = [i for i, l in enumerate(lines) if "self.rewards.alineacion_lateral = RewTerm(" in l]
    assert len(idx) == 1, "no encontre la linea de alineacion_lateral exactamente una vez"
    lines[idx[0] + 1:idx[0] + 1] = [imp, nueva]
    print("linea anadida con peso", peso)
open(F, "w").write("\n".join(lines))
