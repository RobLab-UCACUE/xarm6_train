"""3-dic: anade al cfg la observacion objeto_menos_punta como ULTIMO termino de policy (columnas 37-39).
Uso: python3 ~/xarm6_lab/aplicar_obs_ee_rel.py <escala>           (un numero, p. ej. 20)
     python3 ~/xarm6_lab/aplicar_obs_ee_rel.py <ex,ey,ez>         (por componente, p. ej. 10,40,10)
     python3 ~/xarm6_lab/aplicar_obs_ee_rel.py quitar             (restaura la copia .pre_ee_rel)
Hace copia lift_pinza3_cfg.py.pre_ee_rel antes de modificar."""
import filecmp, os, shutil, sys

ruta = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
copia = ruta + ".pre_ee_rel"
if len(sys.argv) != 2:
    sys.exit(__doc__)
if sys.argv[1] == "quitar":
    if not os.path.exists(copia):
        sys.exit("No hay copia: " + copia)
    shutil.copy2(copia, ruta)
    print("restaurado desde", copia)
    sys.exit(0)
if "," in sys.argv[1]:
    vals = tuple(float(x) for x in sys.argv[1].split(","))
    if len(vals) != 3:
        sys.exit("La escala por componente necesita 3 valores (x,y,z)")
    esc_txt = "(" + ", ".join("%g" % v for v in vals) + ")"
else:
    esc_txt = "%g" % float(sys.argv[1])
lineas = open(ruta).read().split("\n")
if any("objeto_menos_punta" in l for l in lineas):
    sys.exit("Ya aplicado. Para cambiar la escala: 'quitar' y volver a aplicar.")
idx = [i for i, l in enumerate(lineas) if "self.observations.policy.object_position.scale" in l and not l.lstrip().startswith("#")]
if len(idx) != 1:
    sys.exit("Se esperaba 1 linea con object_position.scale, hay %d" % len(idx))
if os.path.exists(copia):
    if not filecmp.cmp(copia, ruta, shallow=False):
        sys.exit("La copia existe y difiere del cfg actual; revisa a mano: " + copia)
else:
    shutil.copy2(ruta, copia)
ln = lineas[idx[0]]
sg = ln[: len(ln) - len(ln.lstrip())]
nuevas = [
    sg + "from xarm6_tasks.observaciones_pinza3 import objeto_menos_punta  # 3-dic (E)",
    sg + "from isaaclab.managers import ObservationTermCfg as ObsTerm  # 3-dic (E)",
    sg + 'self.observations.policy.objeto_menos_punta = ObsTerm(func=objeto_menos_punta, params={"dz_obj": 0.017}, scale=%s)  # 3-dic (E): tomate (1,7 cm bajo su centro) menos punta, marco raiz; ULTIMO termino (columnas 37-39); checkpoints _ee3' % esc_txt,
]
lineas[idx[0] + 1:idx[0] + 1] = nuevas
open(ruta, "w").write("\n".join(lineas))
print("aplicado con escala %s; copia en %s" % (esc_txt, copia))
for l in nuevas:
    print("  +", l.strip())
