import os
from pxr import Usd, UsdPhysics
d = os.path.expanduser("~/xarm6_lab/assets/")
import shutil
shutil.copy(d + "xarm6_pinza3_v2.usd", d + "xarm6_pinza3_v2_dbg.usd")
st = Usd.Stage.Open(d + "xarm6_pinza3_v2_dbg.usd")
for p in st.Traverse():
    s = str(p.GetPath())
    if "/pinza3/" in s and p.HasAPI(UsdPhysics.CollisionAPI):
        es_base = "base_link" in s
        print("COLISION", s, "-> desactivada" if es_base else "")
        if es_base:
            UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr(False)
st.GetRootLayer().Save()
