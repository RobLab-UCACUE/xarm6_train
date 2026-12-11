import argparse
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd, UsdPhysics
from xarm6_tasks.lift_xarm6_cfg import XARM6_CFG

st = Usd.Stage.Open(XARM6_CFG.spawn.usd_path)
print("[S] defaultPrim:", st.GetDefaultPrim().GetPath())
n_col = 0
for prim in st.Traverse():
    marcas = []
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        marcas.append("RAIZ_ARTICULACION")
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
        marcas.append("CUERPO_RIGIDO")
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        n_col += 1
    if prim.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(prim)
        b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
        b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
        marcas.append("JOINT " + prim.GetTypeName() + " " + str(b0) + " -> " + str(b1))
    if marcas:
        print("[S]", prim.GetPath(), marcas)
print("[S] prims con colision:", n_col)
app.close()
