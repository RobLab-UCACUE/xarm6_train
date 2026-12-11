"""25-nov: sube el peso de pinza_vertical de 1.0 a 4.0 en lift_pinza3_cfg.py (copia .pre_peso_vertical)."""
import shutil, os
ruta = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(ruta, ruta + ".pre_peso_vertical")
with open(ruta) as f:
    lineas = f.read().split("\n")
idx = [i for i, l in enumerate(lineas) if "self.rewards.pinza_vertical = RewTerm(" in l]
assert len(idx) == 1, f"esperaba 1 linea, hay {len(idx)}"
l = lineas[idx[0]]
assert "weight=1.0" in l, f"no encuentro weight=1.0 en: {l}"
lineas[idx[0]] = l.replace("weight=1.0", "weight=4.0", 1).rstrip() + "  # 25-nov: peso 1->4 (la inclinacion salia barata)"
with open(ruta, "w") as f:
    f.write("\n".join(lineas))
print("linea", idx[0] + 1, "->", lineas[idx[0]])
