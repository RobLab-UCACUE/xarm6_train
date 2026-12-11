"""8-dic: [G] usa ahora pinza_hacia_abajo (misma inclinacion que aumento_incl y C). Idempotente; respaldo .pre_incl."""
import os, shutil
F = os.path.expanduser("~/xarm6_lab/diagnostico_guia_q1.py")
t = open(F).read()
if "pinza_hacia_abajo(u, eje_local" in t:
    print("ya parcheado"); raise SystemExit
a1 = "from xarm6_tasks.recompensas_pinza3 import _cierre, _tensor, _dist_ee_tomate"
b1 = "from xarm6_tasks.recompensas_pinza3 import _cierre, _tensor, _dist_ee_tomate, pinza_hacia_abajo"
a2 = """            q = _tensor(ee.data.target_quat_w)[..., 0, :]
            incl[t] = torch.acos(torch.clamp(torch.abs(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2)), 0.0, 1.0)) * RAD2DEG
"""
b2 = """            cosv = pinza_hacia_abajo(u, eje_local=(0.0, 0.0, 1.0), potencia=1.0, ee_frame_cfg=cfg_e)
            incl[t] = torch.rad2deg(torch.acos(torch.clamp(cosv, 0.0, 1.0)))
"""
assert a1 in t and a2 in t, "no encuentro el texto a reemplazar; no se cambia nada"
if not os.path.exists(F + ".pre_incl"):
    shutil.copy(F, F + ".pre_incl")
open(F, "w").write(t.replace(a1, b1).replace(a2, b2))
print("parcheado; respaldo:", F + ".pre_incl")
