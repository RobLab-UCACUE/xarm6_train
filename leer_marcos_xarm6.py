import argparse
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd, UsdPhysics, UsdGeom
from xarm6_tasks.lift_xarm6_cfg import XARM6_CFG

st = Usd.Stage.Open(XARM6_CFG.spawn.usd_path)
print("[E] metersPerUnit:", UsdGeom.GetStageMetersPerUnit(st), "upAxis:", UsdGeom.GetStageUpAxis(st))
print("[E] subLayers:", list(st.GetRootLayer().subLayerPaths))

for ruta in ["/UF_ROBOT/gripper", "/UF_ROBOT/gripper/xarm_gripper_base_link", "/UF_ROBOT/link6"]:
    prim = st.GetPrimAtPath(ruta)
    print("[E]", ruta, "tipo:", prim.GetTypeName(),
          "| referencias:", prim.HasAuthoredReferences(), "| payloads:", prim.HasAuthoredPayloads())
    for spec in prim.GetPrimStack():
        print("[E]    definido en:", spec.layer.identifier, spec.path)
    mundo = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    print("[E]    traslacion mundo:", mundo.ExtractTranslation())

for ruta in ["/UF_ROBOT/gripper/root_joint", "/UF_ROBOT/gripper/joints/drive_joint"]:
    j = UsdPhysics.Joint(st.GetPrimAtPath(ruta))
    print("[E]", ruta, "pos0:", j.GetLocalPos0Attr().Get(), "rot0:", j.GetLocalRot0Attr().Get(),
          "pos1:", j.GetLocalPos1Attr().Get(), "rot1:", j.GetLocalRot1Attr().Get())
rev = UsdPhysics.RevoluteJoint(st.GetPrimAtPath("/UF_ROBOT/gripper/joints/drive_joint"))
print("[E] drive_joint eje:", rev.GetAxisAttr().Get(),
      "limites:", rev.GetLowerLimitAttr().Get(), rev.GetUpperLimitAttr().Get())

for prim in st.Traverse():
    ruta = str(prim.GetPath())
    if "/gripper/" in ruta and prim.HasAPI(UsdPhysics.RigidBodyAPI):
        masa = UsdPhysics.MassAPI(prim).GetMassAttr().Get() if prim.HasAPI(UsdPhysics.MassAPI) else None
        print("[E] masa", ruta, masa)
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        apx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None
        print("[E] colision", ruta, prim.GetTypeName(), apx)
app.close()
