import argparse
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd
from xarm6_tasks.lift_xarm6_cfg import XARM6_CFG

st = Usd.Stage.Open(XARM6_CFG.spawn.usd_path)
for ruta in ["/UF_ROBOT", "/UF_ROBOT/gripper"]:
    prim = st.GetPrimAtPath(ruta)
    vsets = prim.GetVariantSets()
    print("[V]", ruta, "variantSets:", list(vsets.GetNames()))
    for nombre in vsets.GetNames():
        vs = vsets.GetVariantSet(nombre)
        print("[V]    ", nombre, "seleccion:", vs.GetVariantSelection(), "opciones:", list(vs.GetVariantNames()))
print("[V] hijos de /UF_ROBOT:", [c.GetName() for c in st.GetPrimAtPath("/UF_ROBOT").GetChildren()])
app.close()
