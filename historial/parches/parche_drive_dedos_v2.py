import os
from pxr import Usd, UsdPhysics
ruta = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2.usd")
st = Usd.Stage.Open(ruta)
for i in (1, 2, 3):
    p = st.GetPrimAtPath(f"/UF_ROBOT/pinza3/joints/dedo{i}_joint")
    d = UsdPhysics.DriveAPI.Apply(p, "angular")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(5.0 / 57.29578)
    d.CreateDampingAttr(0.1 / 57.29578)
    d.CreateMaxForceAttr(1.0)
    d.CreateTargetPositionAttr(0.0)
    print("dedo", i, "drive angular aplicado")
st.GetRootLayer().Save()
