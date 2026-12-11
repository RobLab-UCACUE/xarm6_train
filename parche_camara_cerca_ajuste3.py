import ast, os, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_camara8")
s = open(cfg).read()
cambios = [
    ("self.viewer.eye = (1.2, -0.85, 1.9)", "self.viewer.eye = (1.0, -0.7, 1.9)"),
    ("self.viewer.lookat = (0.35, 0.0, 1.05)", "self.viewer.lookat = (0.35, 0.0, 1.15)"),
]
for viejo, nuevo in cambios:
    assert s.count(viejo) == 1, f"{viejo}: {s.count(viejo)} coincidencias"
    s = s.replace(viejo, nuevo)
ast.parse(s); open(cfg, "w").write(s)
print("parche aplicado; copia:", cfg + ".pre_camara8")
