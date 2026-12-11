import os, py_compile, shutil
f = os.path.expanduser("~/xarm6_lab/xarm6_tasks/eventos_pinza3.py")
shutil.copy(f, os.path.expanduser("~/xarm6_lab/historial/backups/eventos_pinza3.py.pre_inverso"))
t = open(f).read()
viejo = "    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)\n"
assert t.count(viejo) == 1, "no hay exactamente una linea write_root_pose_to_sim_index"
assert "def empezar_sobre_tomate" not in t, "ya esta aplicado"
nuevo = (
    "    if not hasattr(env, \"_tomate_xy\"):\n"
    "        env._tomate_xy = torch.zeros(env.num_envs, 2, device=env.device)\n"
    "    env._tomate_xy[env_ids, 0] = x\n"
    "    env._tomate_xy[env_ids, 1] = y\n"
) + viejo
t = t.replace(viejo, nuevo)
t += '''

def empezar_sobre_tomate(env, env_ids: torch.Tensor, prob: float, tabla: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Curriculo inverso por posicion: con probabilidad `prob`, el brazo empieza en la pose previa (10 cm sobre el agarre) del tomate sorteado.
    q1 = atan2(y, x); q2, q3, q5 por interpolacion lineal de la tabla (r) calculada con la IK; q4, q6 y la pinza quedan por defecto.
    Debe ir DESPUES de reset_tomate_anillo (lee env._tomate_xy) y de los reinicios de articulaciones."""
    import json, os
    if not hasattr(env, "_tomate_xy"):
        return
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    sel = env_ids[torch.rand(len(env_ids), device=env_ids.device) < prob]
    if len(sel) == 0:
        return
    if not hasattr(env, "_tabla_previo"):
        d = json.load(open(os.path.expanduser(tabla)))
        rr = torch.tensor(d["r"], device=env.device, dtype=torch.float32)
        qq = torch.tensor([d["q2"], d["q3"], d["q5"]], device=env.device, dtype=torch.float32).T
        env._tabla_previo = (rr, qq)
    rr, qq = env._tabla_previo
    xy = env._tomate_xy[sel]
    r = torch.linalg.norm(xy, dim=1)
    q1 = torch.atan2(xy[:, 1], xy[:, 0])
    tt = ((r - rr[0]) / (rr[1] - rr[0])).clamp(0.0, len(rr) - 1.001)
    i0 = tt.floor().long()
    fr = (tt - i0)[:, None]
    Q = qq[i0] * (1 - fr) + qq[i0 + 1] * fr
    jp = asset.data.default_joint_pos.torch[sel].clone()
    for nombre, val in (("joint1", q1), ("joint2", Q[:, 0]), ("joint3", Q[:, 1]), ("joint5", Q[:, 2])):
        ids, _ = asset.find_joints(nombre)
        jp[:, ids[0]] = val
    asset.write_joint_position_to_sim_index(position=jp, env_ids=sel)
    asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(jp), env_ids=sel)
'''
open(f, "w").write(t)
py_compile.compile(f, doraise=True)
print("OK: parche aplicado y compilado")
