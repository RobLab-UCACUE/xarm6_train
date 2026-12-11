import os, py_compile, shutil
f = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(f, os.path.expanduser("~/xarm6_lab/historial/backups/lift_pinza3_cfg.py.pre_plataforma"))
L = open(f).read().split("\n")
assert not any("PLATAFORMA_X" in l for l in L), "ya aplicado"
def unica(pref):
    idx = [i for i, l in enumerate(L) if l.strip().startswith(pref)]
    assert len(idx) == 1, "%s: %d coincidencias" % (pref, len(idx))
    return idx[0]
i = unica('self.scene.banda = _caja("Banda"')
L[i + 1:i + 1] = [
    "        # 11-dic: plataforma a la altura de la banda (color de la mesa), en 3 trozos que no se superponen con la banda",
    "        trozos = (",
    '            ("PlataformaA", (PLATAFORMA_X[0], BANDA_X[0]), PLATAFORMA_Y),',
    '            ("PlataformaB", (BANDA_X[0], PLATAFORMA_X[1]), (PLATAFORMA_Y[0], BANDA_Y[0])),',
    '            ("PlataformaC", (BANDA_X[0], PLATAFORMA_X[1]), (BANDA_Y[1], PLATAFORMA_Y[1])),',
    "        )",
    "        for nom, (x0, x1), (y0, y1) in trozos:",
    "            setattr(self.scene, nom.lower(), _caja(nom, (x1 - x0, y1 - y0, BANDA_Z), (0.5 * (x0 + x1), 0.5 * (y0 + y1), BANDA_Z / 2), (0.60, 0.43, 0.30)))",
]
i = unica("BANDA_X, BANDA_Y, BANDA_Z =")
L[i:i + 1] = [
    "BANDA_X, BANDA_Y, BANDA_Z = (0.252, 0.728), (-0.540, 0.548), 0.087  # 11-dic: tamano ORIGINAL (se habia ensanchado; el usuario prefiere la banda como antes)",
    "PLATAFORMA_X, PLATAFORMA_Y = (0.0, 0.70), (-0.68, 0.68)  # 11-dic: apoyo del tomate a la altura de la banda, cubre r<=0,65 m y q1 +-90; va en 3 trozos alrededor de la banda",
]
open(f, "w").write("\n".join(L))
py_compile.compile(f, doraise=True)
print("OK plataforma aplicada y compilada")
