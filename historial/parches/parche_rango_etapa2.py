import ast, os, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
s = open(cfg).read()
viejo = '{"x": (-0.01, 0.01), "y": (-0.015, 0.015), "z": (0.0, 0.0)}  # 24-nov: L1 quitada'
nuevo = '{"x": (-0.025, 0.025), "y": (-0.04, 0.05), "z": (0.0, 0.0)}  # 24-nov: L1 quitada, ETAPA 2'
assert s.count(viejo) == 1, f"{s.count(viejo)} coincidencias"
shutil.copy(cfg, cfg + ".pre_etapa2")
s = s.replace(viejo, nuevo)
ast.parse(s); open(cfg, "w").write(s)
print("parche aplicado; copia:", cfg + ".pre_etapa2")
