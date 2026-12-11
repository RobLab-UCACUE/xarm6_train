import os
from pxr import Usd
ruta = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2.usd")
st = Usd.Stage.Open(ruta)
for i in (1, 2, 3):
    p = st.GetPrimAtPath(f"/UF_ROBOT/pinza3/joints/dedo{i}_joint")
    for n in list(p.GetPropertyNames()):
        if n.startswith("physxMimicJoint:"):
            p.RemoveProperty(n)
    p.RemoveAppliedSchema("PhysxMimicJointAPI:rotY")
    print("dedo", i, "props mimic restantes:", [n for n in p.GetPropertyNames() if "mimic" in n.lower()])
st.GetRootLayer().Save()

t = os.path.expanduser("~/xarm6_lab/prueba_pinza3_v2.py")
s = open(t).read()
a = 'actuators={"todas": ImplicitActuatorCfg(joint_names_expr=[".*"], stiffness=None, damping=None)},'
b = ('actuators={\n'
     '        "brazo_placa": ImplicitActuatorCfg(joint_names_expr=["joint.*", "placa_joint"], stiffness=None, damping=None),\n'
     '        "dedos": ImplicitActuatorCfg(joint_names_expr=["dedo.*_joint"], stiffness=5.0, damping=0.1, effort_limit_sim=1.0),\n'
     '    },')
c = "            robot.set_joint_position_target_index(target=tgt)\n"
d = ("            tgt[:, fid] = torch.clamp(-G * robot.data.joint_pos.torch[:, pid:pid + 1],\n"
     "                                      min=float(lim[fid[0]][0]), max=float(lim[fid[0]][1])).expand(-1, 3)\n" + c)
assert s.count(a) == 1 and s.count(c) == 1
open(t, "w").write(s.replace(a, b).replace(c, d))
print("prueba parcheada")
