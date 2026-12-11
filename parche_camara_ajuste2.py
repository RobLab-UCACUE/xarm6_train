import ast, os, re, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_camara4")
s = open(cfg).read()
# (patrón de la línea antigua, valor nuevo); cada patrón debe coincidir 1 vez
cambios = [
    (r"self\.viewer\.eye = \(4\.0, 4\.0, 3\.5\)|self\.viewer\.eye = \(3\.7, 3\.7, 2\.8\)",
     "self.viewer.eye = (3.8, 3.8, 2.4)"),
    (r"self\.viewer\.lookat = \(0\.0, 0\.0, 0\.2\)|self\.viewer\.lookat = \(0\.3, 0\.3, 0\.0\)",
     "self.viewer.lookat = (0.3, 0.3, 0.0)"),
    (r"self\.viewer\.eye = \(1\.6, -1\.3, 0\.9\)|self\.viewer\.eye = \(1\.3, -0\.9, 1\.15\)",
     "self.viewer.eye = (1.2, -0.85, 1.5)"),
    (r"self\.viewer\.lookat = \(0\.35, 0\.0, 0\.4\)",
     "self.viewer.lookat = (0.35, 0.0, 0.55)"),
]
for pat, nuevo in cambios:
    n = len(re.findall(pat, s))
    assert n == 1, f"{pat}: {n} coincidencias"
    s = re.sub(pat, nuevo, s)
ast.parse(s); open(cfg, "w").write(s)
print("parche aplicado; copia:", cfg + ".pre_camara4")
