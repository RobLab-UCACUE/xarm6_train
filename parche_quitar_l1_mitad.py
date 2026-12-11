import ast, shutil
cfg = "/home/alejandr05/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py"
shutil.copy(cfg, cfg + ".pre_l1")
L = open(cfg).read().split("\n")
ids = [i for i, l in enumerate(L) if l.lstrip().startswith('self.events.reset_object_position.params["pose_range"] = {"x": (0.0, 0.0)')]
assert len(ids) == 1, f"coincidencias: {len(ids)}"
S = " " * 8
L[ids[0]] = S + 'self.events.reset_object_position.params["pose_range"] = {"x": (-0.025, 0.025), "y": (-0.075, 0.10), "z": (0.0, 0.0)}  # 24-nov: L1 quitada a MITAD de RANGO_TOMATE (antes fijo)'
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)
print("parche aplicado; copia:", cfg + ".pre_l1")
