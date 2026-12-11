import ast, shutil
cfg = "/home/alejandr05/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py"
shutil.copy(cfg, cfg + ".pre_etapa1")
L = open(cfg).read().split("\n")
ids = [i for i, l in enumerate(L) if l.lstrip().startswith('self.events.reset_object_position.params["pose_range"] = {"x": (-0.025, 0.025)')]
assert len(ids) == 1, f"coincidencias: {len(ids)}"
S = " " * 8
L[ids[0]] = S + 'self.events.reset_object_position.params["pose_range"] = {"x": (-0.01, 0.01), "y": (-0.015, 0.015), "z": (0.0, 0.0)}  # 24-nov: L1 quitada, ETAPA 1 (x +-1 cm, y +-1,5 cm)'
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)
print("parche aplicado; copia:", cfg + ".pre_etapa1")
