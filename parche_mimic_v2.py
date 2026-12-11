from pxr import Usd, Sdf
import shutil, os
ruta = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2.usd")
shutil.copy(ruta, ruta + ".bak")
st = Usd.Stage.Open(ruta)
for i in (1, 2, 3):
    p = st.GetPrimAtPath(f"/UF_ROBOT/pinza3/joints/dedo{i}_joint")
    gear = p.GetAttribute("physxMimicJoint:rotX:gearing").Get()
    ref = p.GetRelationship("physxMimicJoint:rotX:referenceJoint").GetTargets()
    for n in list(p.GetPropertyNames()):
        if n.startswith("physxMimicJoint:rotX:"):
            p.RemoveProperty(n)
    p.AddAppliedSchema("PhysxJointAPI")
    p.AddAppliedSchema("PhysxMimicJointAPI:rotY")
    pre = "physxMimicJoint:rotY:"
    p.CreateAttribute(pre + "gearing", Sdf.ValueTypeNames.Float).Set(gear)
    p.CreateAttribute(pre + "offset", Sdf.ValueTypeNames.Float).Set(0.0)
    p.CreateAttribute(pre + "naturalFrequency", Sdf.ValueTypeNames.Float).Set(2500.0)
    p.CreateAttribute(pre + "dampingRatio", Sdf.ValueTypeNames.Float).Set(0.005)
    p.CreateAttribute(pre + "referenceJointAxis", Sdf.ValueTypeNames.Token).Set("transZ")
    p.CreateRelationship(pre + "referenceJoint").SetTargets(ref)
    print("dedo", i, p.GetAppliedSchemas(), "gearing", gear)
st.GetRootLayer().Save()
