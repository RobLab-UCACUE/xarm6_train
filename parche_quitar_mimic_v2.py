import os
from pxr import Usd, Sdf
ruta = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2.usd")
st = Usd.Stage.Open(ruta)
capa = st.GetRootLayer()
for i in (1, 2, 3):
    spec = capa.GetPrimAtPath(f"/UF_ROBOT/pinza3/joints/dedo{i}_joint")
    antes = spec.GetInfo("apiSchemas")
    nuevo = Sdf.TokenListOp()
    for campo in ("explicitItems", "prependedItems", "appendedItems", "addedItems"):
        setattr(nuevo, campo, [x for x in getattr(antes, campo) if "Mimic" not in x])
    spec.SetInfo("apiSchemas", nuevo)
    print("dedo", i, "ANTES:", antes.GetAddedOrExplicitItems(), "| DESPUES:", nuevo.GetAddedOrExplicitItems())
capa.Save()
