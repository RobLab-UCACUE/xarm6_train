import ast, os, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_camara10")
s = open(cfg).read()
cambios = [
    ('self.viewer.origin_type = "asset_root"\n            self.viewer.asset_name = "robot"',
     'self.viewer.origin_type = "world"'),
    ("self.viewer.eye = (1.3, -0.9, 1.2)", "self.viewer.eye = (2.55, -2.15, 1.2)"),
    ("self.viewer.lookat = (0.3, 0.0, 0.3)", "self.viewer.lookat = (1.55, -1.25, 0.3)"),
]
for viejo, nuevo in cambios:
    assert s.count(viejo) == 1, f"{viejo}: {s.count(viejo)} coincidencias"
    s = s.replace(viejo, nuevo)
ast.parse(s); open(cfg, "w").write(s)
print("parche aplicado; copia:", cfg + ".pre_camara10")
