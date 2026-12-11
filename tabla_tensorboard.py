"""Lee los eventos de TensorBoard de una corrida y saca una tabla cada N iteraciones (CSV + pantalla).
Uso: python tabla_tensorboard.py CARPETA_CORRIDA [CADA=50] [--etiquetas]"""
import csv
import glob
import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

if len(sys.argv) < 2:
    sys.exit(__doc__)
run = os.path.expanduser(sys.argv[1]).rstrip("/")
cada = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 50
eventos = sorted(glob.glob(os.path.join(run, "events.out.tfevents.*")))
if not eventos:
    sys.exit(f"No hay events.out.tfevents.* en {run}")
ea = EventAccumulator(run, size_guidance={"scalars": 0})  # 0 = cargar todo
ea.Reload()
tags = sorted(ea.Tags()["scalars"])
if "--etiquetas" in sys.argv:
    print("\n".join(tags))
    sys.exit(0)
datos = {t: {e.step: e.value for e in ea.Scalars(t)} for t in tags}
ref = [t for t in tags if t.endswith("mean_reward")]
pasos = sorted(datos[ref[0]]) if ref else sorted({p for d in datos.values() for p in d})
ultimo = pasos[-1]
sel = [p for p in pasos if p % cada == 0 or p == ultimo]
salida = os.path.join(run, f"tabla_cada{cada}.csv")
with open(salida, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["it"] + tags)
    for p in sel:
        w.writerow([p] + [("" if p not in datos[t] else f"{datos[t][p]:.5g}") for t in tags])
# resumen en pantalla con las columnas que mas interesan (si existen)
claves = ["mean_std", "mean_reward", "mean_episode_length", "reaching_object", "agarre_tomate", "lifting_object",
          "pinza_vertical", "tomate_rueda", "terminacion", "cierre_lejos", "altura_en_pinza", "success_rate", "object_dropping", "time_out"]
cols = [t for k in claves for t in tags if t.endswith(k)]
print("it\t" + "\t".join(c.split("/")[-1] for c in cols))
for p in sel:
    print(f"{p}\t" + "\t".join(("-" if p not in datos[c] else f"{datos[c][p]:.4g}") for c in cols))
print(f"\nCSV ({len(tags)} columnas, {len(sel)} filas): {salida}")
