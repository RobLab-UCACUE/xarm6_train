import ast, os, shutil
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_camara2")
L = open(cfg).read().split("\n")
pref = ['self.viewer.origin_type = "env"', 'self.viewer.env_index = 0', 'self.viewer.eye = (1.0, -0.8, 0.55)', 'self.viewer.lookat = (0.45, 0.0, 0.2)']
ids = []
for p in pref:
    m = [i for i, l in enumerate(L) if l.lstrip().startswith(p)]
    assert len(m) == 1, f"{p}: {len(m)} coincidencias"
    ids.append(m[0])
assert ids == list(range(ids[0], ids[0] + 4)), f"las 4 lineas no son consecutivas: {ids}"
S = " " * 8
nuevo = [
    S + '_cam = os.environ.get("CAMARA", "cerca")  # 24-nov: CAMARA=todos para ver los 4 entornos (solo afecta al video)',
    S + 'if _cam == "todos":',
    S + '    self.viewer.origin_type = "world"',
    S + '    self.viewer.eye = (4.0, 4.0, 3.5)',
    S + '    self.viewer.lookat = (0.0, 0.0, 0.2)',
    S + 'else:',
    S + '    self.viewer.origin_type = "env"',
    S + '    self.viewer.env_index = 0',
    S + '    self.viewer.eye = (1.6, -1.3, 0.9)  # estimacion, afinar mirando el video',
    S + '    self.viewer.lookat = (0.35, 0.0, 0.4)',
]
L[ids[0]:ids[0] + 4] = nuevo
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)
print("parche aplicado; copia:", cfg + ".pre_camara2")
