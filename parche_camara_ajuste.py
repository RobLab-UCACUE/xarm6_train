import ast, os, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_camara3")
s = open(cfg).read()
cambios = [
    ("self.viewer.eye = (4.0, 4.0, 3.5)", "self.viewer.eye = (3.7, 3.7, 2.8)"),
    ("self.viewer.lookat = (0.0, 0.0, 0.2)", "self.viewer.lookat = (0.3, 0.3, 0.0)"),
    ("self.viewer.eye = (1.6, -1.3, 0.9)", "self.viewer.eye = (1.3, -0.9, 1.15)"),
]
for viejo, nuevo in cambios:
    assert s.count(viejo) == 1, f"{viejo}: {s.count(viejo)} coincidencias"
    s = s.replace(viejo, nuevo)
ast.parse(s); open(cfg, "w").write(s)
print("parche aplicado; copia:", cfg + ".pre_camara3")
