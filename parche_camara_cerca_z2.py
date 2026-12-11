import ast, os, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_camara7")
s = open(cfg).read()
viejo = "self.viewer.lookat = (0.35, 0.0, 1.3)"
nuevo = "self.viewer.lookat = (0.35, 0.0, 1.05)"
assert s.count(viejo) == 1, f"{viejo}: {s.count(viejo)} coincidencias"
s = s.replace(viejo, nuevo)
ast.parse(s); open(cfg, "w").write(s)
print("parche aplicado; copia:", cfg + ".pre_camara7")
