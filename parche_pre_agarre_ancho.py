"""27-nov: anade pre_agarre_ancho (copia de pre_agarre con std 0.04) al cfg y su columna a la tabla."""
import shutil

base = "/home/alejandr05/xarm6_lab"
cfg = base + "/xarm6_tasks/lift_pinza3_cfg.py"
tabla = base + "/tabla_resultados_entrenamiento.sh"

lineas = open(cfg).read().split("\n")
idx = [i for i, l in enumerate(lineas) if l.strip().startswith("self.rewards.pre_agarre = RewTerm(")]
assert len(idx) == 1, "pre_agarre: se esperaba 1 linea, hay %d; no se escribe nada" % len(idx)
assert not any("pre_agarre_ancho" in l for l in lineas), "ya existe pre_agarre_ancho; no se escribe nada"
t = open(tabla).read()
assert t.count("muneca_joint5") == 1, "muneca_joint5 en la tabla: se esperaba 1 vez, hay %d; no se escribe nada" % t.count("muneca_joint5")

i = idx[0]
sangria = lineas[i][: len(lineas[i]) - len(lineas[i].lstrip())]
nueva = (sangria + 'self.rewards.pre_agarre_ancho = RewTerm(func=pre_agarre, weight=4.0, '
         'params={"dz_obj": 0.017, "std_xy": 0.04, "std_z": 0.04, "eje_local": EJE_PINZA, "potencia": 8.0})'
         '  # 27-nov: guia de cercania 3-6 cm (copia ancha de pre_agarre)')
lineas.insert(i + 1, nueva)

shutil.copy(cfg, cfg + ".pre_ancho")
shutil.copy(tabla, tabla + ".pre_ancho")
open(cfg, "w").write("\n".join(lineas))
open(tabla, "w").write(t.replace("muneca_joint5", "muneca_joint5 pre_agarre_ancho"))
print("parche aplicado (copias .pre_ancho)")
