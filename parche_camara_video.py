import ast, os, shutil
base = os.path.expanduser("~/IsaacLab/source/isaaclab/isaaclab/envs/manager_based_env_cfg.py")
assert os.path.exists(base), f"no existe {base}"
assert "viewer: ViewerCfg" in open(base).read(), "ManagerBasedEnvCfg no declara 'viewer: ViewerCfg'; no toco nada"
cfg = os.path.expanduser("~/xarm6_lab/xarm6_tasks/lift_pinza3_cfg.py")
shutil.copy(cfg, cfg + ".pre_camara")
L = open(cfg).read().split("\n")
ids = [i for i, l in enumerate(L) if l.lstrip().startswith('self.events.reset_object_position.params["pose_range"] = {"x": (-0.01')]
assert len(ids) == 1, f"coincidencias: {len(ids)}"
S = " " * 8
L[ids[0] + 1:ids[0] + 1] = [
    S + 'self.viewer.origin_type = "env"  # 24-nov: camara del video centrada en el entorno 0',
    S + 'self.viewer.env_index = 0',
    S + 'self.viewer.eye = (1.0, -0.8, 0.55)  # estimacion, afinar mirando el video',
    S + 'self.viewer.lookat = (0.45, 0.0, 0.2)',
]
txt = "\n".join(L); ast.parse(txt); open(cfg, "w").write(txt)
print("parche aplicado; copia:", cfg + ".pre_camara")
