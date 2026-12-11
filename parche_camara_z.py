import ast, os, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_camara5")
s = open(cfg).read()
cambios = [
    ("self.viewer.eye = (3.8, 3.8, 2.4)", "self.viewer.eye = (3.8, 3.8, 2.0)"),
    ("self.viewer.eye = (1.2, -0.85, 1.5)", "self.viewer.eye = (1.2, -0.85, 1.9)"),
    ("self.viewer.lookat = (0.35, 0.0, 0.55)", "self.viewer.lookat = (0.35, 0.0, 0.9)"),
]
for viejo, nuevo in cambios:
    assert s.count(viejo) == 1, f"{viejo}: {s.count(viejo)} coincidencias"
    s = s.replace(viejo, nuevo)
ast.parse(s); open(cfg, "w").write(s)
print("parche aplicado; copia:", cfg + ".pre_camara5")
