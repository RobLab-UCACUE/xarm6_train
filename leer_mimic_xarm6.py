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
for prim in st.Traverse():
    ruta = str(prim.GetPath())
    if "/gripper/joints/" in ruta and prim.IsA(UsdPhysics.Joint):
        j = UsdPhysics.Joint(prim)
        extra = {a.GetName(): a.Get() for a in prim.GetAttributes()
                 if any(k in a.GetName().lower() for k in ("mimic", "gearing", "referencejoint"))}
        rels = {r.GetName(): [str(t) for t in r.GetTargets()] for r in prim.GetRelationships()
                if "mimic" in r.GetName().lower()}
        print("[M]", ruta, prim.GetTypeName(),
              "| excluida de la articulacion:", j.GetExcludeFromArticulationAttr().Get(),
              "| schemas:", list(prim.GetAppliedSchemas()),
              "| atributos mimic:", extra, "| relaciones mimic:", rels)
app.close()
