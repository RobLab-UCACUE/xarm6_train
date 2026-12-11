import argparse
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd, UsdPhysics
from xarm6_tasks.lift_xarm6_cfg import XARM6_CFG

ruta = XARM6_CFG.spawn.usd_path
print("[G] USD:", ruta)
st = Usd.Stage.Open(ruta)
for prim in st.Traverse():
    if prim.IsA(UsdPhysics.RevoluteJoint) or prim.IsA(UsdPhysics.PrismaticJoint):
        tipo = "revolute" if prim.IsA(UsdPhysics.RevoluteJoint) else "prismatic"
        for eje in ("angular", "linear"):
            if prim.HasAPI(UsdPhysics.DriveAPI, eje):
                d = UsdPhysics.DriveAPI(prim, eje)
                print("[G]", prim.GetName(), tipo, eje,
                      "stiffness =", d.GetStiffnessAttr().Get(),
                      "damping =", d.GetDampingAttr().Get(),
                      "maxForce =", d.GetMaxForceAttr().Get())
app.close()
