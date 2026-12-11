import argparse, json, math, os, struct
import numpy as np
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd, UsdGeom, UsdPhysics, Gf, Vt
from xarm6_tasks.lift_xarm6_cfg import XARM6_CFG

# ---------------- parametros (todo ajustable aqui) ----------------
CARPETA = os.path.expanduser("~/Documentos/Claude/xArm6/gripper_assets")
SALIDA = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3.usd")
PIVOTE_Z = 0.13            # altura del pivote desde la cara de la base (m)
PIVOTE_X = 0.0392          # radio del pivote (m), agujeros M3 del dedo
R_PUNTA_CAD = 0.0384       # radio de la cara de punta en la pose del CAD (m)
R_PUNTA_ABIERTA = 0.0779   # del hexagono 12,4 / 2,2 cm
R_PUNTA_CERRADA = 0.00635  # puntas vecinas se tocan
LARGO_BASE_PUNTA = 0.216   # cara de la base a la punta (m)
MASA_TOTAL = 0.668         # kg (paper)
DENSIDAD = 1180.0          # kg/m3 (Tabla 2)
RIGIDEZ_RAD = 2.0          # N*m/rad  (valor inicial, a ajustar)
AMORT_RAD = 0.04           # N*m*s/rad (valor inicial, a ajustar)
FUERZA_MAX = 5.0           # N*m
RAIZ = "/UF_ROBOT/pinza3"

# ---------------- utilidades ----------------
def leer_stl_binario(ruta):
    n_bytes = os.path.getsize(ruta)
    with open(ruta, "rb") as f:
        f.read(80)
        n = struct.unpack("<I", f.read(4))[0]
        if n_bytes != 84 + 50 * n:
            raise RuntimeError("STL no es binario o esta corrupto: " + ruta)
        tipo = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
        datos = np.frombuffer(f.read(n * 50), dtype=tipo, count=n)
    return datos["v"].reshape(-1, 3)

def definir_malla(stage, ruta, pts, color):
    uniq, inv = np.unique(pts, axis=0, return_inverse=True)
    inv = inv.reshape(-1).astype(np.int32)
    m = UsdGeom.Mesh.Define(stage, ruta)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(uniq.astype(np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(inv) // 3, 3, dtype=np.int32)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(inv))
    m.CreateSubdivisionSchemeAttr("none")
    m.CreateExtentAttr([Gf.Vec3f(*[float(x) for x in uniq.min(0)]), Gf.Vec3f(*[float(x) for x in uniq.max(0)])])
    m.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    return m

def cuerpo_rigido(stage, ruta, masa):
    prim = stage.DefinePrim(ruta, "Xform")
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(masa))
    return prim

# ---------------- datos de entrada ----------------
info = json.load(open(os.path.join(CARPETA, "gripper_info.json")))
angulos = info["angulos_dedos_grados_marco_pinza"]
masa_dedo = info["volumen_dedo_mm3"] * 1e-9 * DENSIDAD
masa_cuerpo = MASA_TOTAL - 3 * masa_dedo
L = LARGO_BASE_PUNTA - PIVOTE_Z
lim_abre = math.degrees(math.asin((R_PUNTA_ABIERTA - R_PUNTA_CAD) / L))
lim_cierra = -math.degrees(math.asin((R_PUNTA_CAD - R_PUNTA_CERRADA) / L))
k_deg = RIGIDEZ_RAD * math.pi / 180.0
c_deg = AMORT_RAD * math.pi / 180.0
print("[N] masa dedo (kg):", round(masa_dedo, 5), "masa cuerpo (kg):", round(masa_cuerpo, 5))
print("[N] pivote z =", PIVOTE_Z, "largo al extremo =", round(L, 4),
      "limites (deg): cierra", round(lim_cierra, 2), "abre", round(lim_abre, 2))

# ---------------- marco de link6 en el USD original ----------------
fuente = XARM6_CFG.spawn.usd_path
st0 = Usd.Stage.Open(fuente)
m_l6 = UsdGeom.Xformable(st0.GetPrimAtPath("/UF_ROBOT/link6")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
m_uf = UsdGeom.Xformable(st0.GetPrimAtPath("/UF_ROBOT")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
m_rel = m_l6 * m_uf.GetInverse()
print("[N] traslacion de link6 respecto a /UF_ROBOT:", m_rel.ExtractTranslation())

# ---------------- nuevo USD ----------------
out = Usd.Stage.CreateNew(SALIDA)
UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(out, 1.0)
robot = out.DefinePrim("/UF_ROBOT", "Xform")
robot.GetReferences().AddReference(fuente)
robot.GetVariantSets().GetVariantSet("Variant_Set").SetVariantSelection("None")
out.SetDefaultPrim(robot)

pinza = out.DefinePrim(RAIZ, "Xform")
UsdGeom.Xformable(pinza).AddTransformOp().Set(m_rel)
out.DefinePrim(RAIZ + "/joints", "Scope")

# base: malla visual + cilindro de colision simple
base_ruta = RAIZ + "/base_link"
cuerpo_rigido(out, base_ruta, masa_cuerpo)
pts_cuerpo = leer_stl_binario(os.path.join(CARPETA, "cuerpo.stl"))
definir_malla(out, base_ruta + "/visual", pts_cuerpo, (0.6, 0.6, 0.6))
cil = UsdGeom.Cylinder.Define(out, base_ruta + "/colision")
cil.CreateRadiusAttr(0.0375)
cil.CreateHeightAttr(0.145)
cil.CreateAxisAttr("Z")
UsdGeom.Xformable(cil).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.0725))
cil.CreatePurposeAttr("guide")
UsdPhysics.CollisionAPI.Apply(cil.GetPrim())

# union fija a link6
fijo = UsdPhysics.FixedJoint.Define(out, RAIZ + "/joints/brida_fija")
fijo.CreateBody0Rel().SetTargets(["/UF_ROBOT/link6"])
fijo.CreateBody1Rel().SetTargets([base_ruta])
fijo.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
fijo.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
fijo.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
fijo.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))

# dedos
pts_dedo = leer_stl_binario(os.path.join(CARPETA, "dedo_local.stl"))
for i, ang in enumerate(angulos, start=1):
    ruta = RAIZ + "/dedo%d" % i
    prim = cuerpo_rigido(out, ruta, masa_dedo)
    UsdGeom.Xformable(prim).AddRotateZOp().Set(float(ang))
    m = definir_malla(out, ruta + "/malla", pts_dedo, (0.95, 0.7, 0.72))
    UsdPhysics.CollisionAPI.Apply(m.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim()).CreateApproximationAttr("convexHull")

    a = math.radians(ang)
    j = UsdPhysics.RevoluteJoint.Define(out, RAIZ + "/joints/dedo%d_joint" % i)
    j.CreateBody0Rel().SetTargets([base_ruta])
    j.CreateBody1Rel().SetTargets([ruta])
    j.CreateAxisAttr("Y")
    j.CreateLocalPos0Attr(Gf.Vec3f(PIVOTE_X * math.cos(a), PIVOTE_X * math.sin(a), PIVOTE_Z))
    j.CreateLocalRot0Attr(Gf.Quatf(math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)))
    j.CreateLocalPos1Attr(Gf.Vec3f(PIVOTE_X, 0, PIVOTE_Z))
    j.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    j.CreateLowerLimitAttr(lim_cierra)
    j.CreateUpperLimitAttr(lim_abre)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(k_deg)
    d.CreateDampingAttr(c_deg)
    d.CreateMaxForceAttr(FUERZA_MAX)
    d.CreateTargetPositionAttr(0.0)

out.GetRootLayer().Save()
print("[N] guardado:", SALIDA)

# ---------------- verificacion ----------------
v = Usd.Stage.Open(SALIDA)
print("[N] /UF_ROBOT/gripper existe:", v.GetPrimAtPath("/UF_ROBOT/gripper").IsValid())
print("[N] Variant_Set:", v.GetPrimAtPath("/UF_ROBOT").GetVariantSets().GetVariantSet("Variant_Set").GetVariantSelection())
for prim in v.Traverse():
    ruta = str(prim.GetPath())
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        print("[N] raiz de articulacion:", ruta)
    if prim.HasAPI(UsdPhysics.RigidBodyAPI) and "pinza3" in ruta:
        print("[N] cuerpo:", ruta, "masa", UsdPhysics.MassAPI(prim).GetMassAttr().Get())
    if prim.IsA(UsdPhysics.Joint) and "pinza3" in ruta:
        print("[N] joint:", ruta, prim.GetTypeName())
for n in ["link1", "link6", "joints", "world"]:
    print("[N] existe /UF_ROBOT/%s:" % n, v.GetPrimAtPath("/UF_ROBOT/" + n).IsValid())
app.close()
