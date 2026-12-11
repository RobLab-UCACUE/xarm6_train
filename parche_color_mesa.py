import ast, os, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_color")
L = open(cfg).read().split("\n")
ids = [i for i, l in enumerate(L) if l.lstrip().startswith('table: AssetBaseCfg = _caja("Mesa"')]
assert len(ids) == 1, f"coincidencias: {len(ids)}"
assert L[ids[0]].count("(0.85, 0.78, 0.65)") == 1, "no encuentro el color esperado en esa linea"
L[ids[0]] = L[ids[0]].replace("(0.85, 0.78, 0.65)", "(0.60, 0.43, 0.30)") + "  # 24-nov: cafe con leche para distinguir el brazo (antes (0.85, 0.78, 0.65))"
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)
print("parche aplicado; copia:", cfg + ".pre_color")
