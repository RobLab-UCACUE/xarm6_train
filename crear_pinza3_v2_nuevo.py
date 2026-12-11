import argparse, json, math, os, struct
import numpy as np
from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
app = AppLauncher(args).app

from pxr import Usd, UsdGeom, UsdPhysics, Gf, Vt, Sdf
from xarm6_tasks.lift_xarm6_cfg import XARM6_CFG

# ---------------- parametros (todo ajustable aqui) ----------------
V1 = os.path.expanduser("~/Documentos/Claude/xArm6/gripper_assets")        # gripper_info.json
V2 = os.path.expanduser("~/xarm6_lab/assets/gripper_assets_v2")            # mallas separadas
SALIDA = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2_regen.usd")
PIVOTE_X, PIVOTE_Z = 0.0392, 0.141     # anclaje del dedo en la placa fija
PUNTA = (0.0384, 0.214)                # cara interior de la punta (radio, z) en el marco del dedo
R_ABIERTA, R_CERRADA = 0.0779, 0.00635
CARRERA_ABRE, CARRERA_CIERRA = 0.025, 0.020   # m desde la pose del CAD (positivo = cierra)
MASA_TOTAL = 0.668
DENSIDAD = 1180.0
RIGIDEZ_PLACA = 700.0                  # N/m   (valor inicial)
AMORT_PLACA = 20.0                     # N*s/m (valor inicial)
FUERZA_PLACA = 30.0                    # N
NAT_FREQ, AMORT_RATIO = 2500.0, 0.005  # los mismos del mimic de la pinza original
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

def resolver(f, objetivo, a, b):
    for _ in range(80):
        m = 0.5 * (a + b)
        if (f(a) - objetivo) * (f(m) - objetivo) <= 0:
            b = m
        else:
            a = m
    return 0.5 * (a + b)

def aplicar_drive_dedo(prim):
    # parche del USD v2 (2026-11-13): sin mimic; drive angular para que Isaac Lab pueda accionar el dedo
    prim.AddAppliedSchema("PhysxJointAPI")
    d = UsdPhysics.DriveAPI.Apply(prim, "angular")
    d.CreateTypeAttr("force")
    d.CreateStiffnessAttr(5.0 / 57.29578)   # 5 N*m/rad, por grado
    d.CreateDampingAttr(0.1 / 57.29578)     # 0,1 N*m*s/rad, por grado
    d.CreateMaxForceAttr(1.0)
    d.CreateTargetPositionAttr(0.0)

# ---------------- datos y calculos ----------------
info1 = json.load(open(os.path.join(V1, "gripper_info.json")))
info2 = json.load(open(os.path.join(V2, "info_v2.json")))
angulos = info1["angulos_dedos_grados_marco_pinza"]
masa_dedo = info1["volumen_dedo_mm3"] * 1e-9 * DENSIDAD
frac_raiz = info2["vol_dedo_raiz_m3"] / (info2["vol_dedo_raiz_m3"] + info2["vol_dedo_punta_m3"])
masa_raiz, masa_punta = masa_dedo * frac_raiz, masa_dedo * (1 - frac_raiz)
masa_cuerpo = MASA_TOTAL - 3 * masa_dedo
frac_placa = info2["vol_movil_mm3"] / (info2["vol_movil_mm3"] + info2["vol_fijo_mm3"])
masa_placa = masa_cuerpo * frac_placa + 3 * masa_raiz      # placa + las 3 raices atornilladas
masa_base = MASA_TOTAL - 3 * masa_punta - masa_placa

dx, dz = PUNTA[0] - PIVOTE_X, PUNTA[1] - PIVOTE_Z
radio = lambda th: PIVOTE_X + dx * math.cos(th) + dz * math.sin(th)
th_abre = resolver(radio, R_ABIERTA, 0.0, 1.2)
th_cierra = resolver(radio, R_CERRADA, -1.2, 0.0)
GANANCIA = (th_abre - th_cierra) / (CARRERA_ABRE + CARRERA_CIERRA)   # rad de dedo por m de placa
print("[N] masas (kg): dedo", round(masa_dedo, 5), "raiz", round(masa_raiz, 5), "punta", round(masa_punta, 5),
      "| placa+raices", round(masa_placa, 5), "| base", round(masa_base, 5),
      "| suma", round(masa_base + masa_placa + 3 * masa_punta, 5))
print("[N] angulos del dedo (deg): abre", round(math.degrees(th_abre), 2), "cierra", round(math.degrees(th_cierra), 2),
      "| ganancia", round(GANANCIA, 3), "rad/m =", round(math.degrees(GANANCIA) / 1000, 4), "deg/mm")

fuente = XARM6_CFG.spawn.usd_path
st0 = Usd.Stage.Open(fuente)
m_l6 = UsdGeom.Xformable(st0.GetPrimAtPath("/UF_ROBOT/link6")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
m_uf = UsdGeom.Xformable(st0.GetPrimAtPath("/UF_ROBOT")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
m_rel = m_l6 * m_uf.GetInverse()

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

# base fija: malla del cuerpo fijo + cilindro de colision simple
base_ruta = RAIZ + "/base_link"
cuerpo_rigido(out, base_ruta, masa_base)
definir_malla(out, base_ruta + "/visual", leer_stl_binario(os.path.join(V2, "cuerpo_fijo.stl")), (0.6, 0.6, 0.6))
cil = UsdGeom.Cylinder.Define(out, base_ruta + "/colision")
cil.CreateRadiusAttr(0.0375)
cil.CreateHeightAttr(0.145)
cil.CreateAxisAttr("Z")
UsdGeom.Xformable(cil).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.0725))
cil.CreatePurposeAttr("guide")
UsdPhysics.CollisionAPI.Apply(cil.GetPrim())

fijo = UsdPhysics.FixedJoint.Define(out, RAIZ + "/joints/brida_fija")
fijo.CreateBody0Rel().SetTargets(["/UF_ROBOT/link6"])
fijo.CreateBody1Rel().SetTargets([base_ruta])
fijo.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
fijo.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
fijo.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
fijo.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))

# placa movil (con las 3 raices de los dedos atornilladas): sin colision, inercia de caja
placa_ruta = RAIZ + "/placa"
pp = cuerpo_rigido(out, placa_ruta, masa_placa)
pts_placa = leer_stl_binario(os.path.join(V2, "placa_movil.stl"))
definir_malla(out, placa_ruta + "/visual", pts_placa, (0.45, 0.45, 0.5))
lo, hi = pts_placa.min(0), pts_placa.max(0)
ext, cen = (hi - lo), 0.5 * (hi + lo)
inercia = [masa_placa * (ext[(k + 1) % 3] ** 2 + ext[(k + 2) % 3] ** 2) / 12.0 for k in range(3)]
mpl = UsdPhysics.MassAPI(pp)
mpl.CreateCenterOfMassAttr(Gf.Vec3f(*[float(c) for c in cen]))
mpl.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(i) for i in inercia]))
pts_raiz = leer_stl_binario(os.path.join(V2, "dedo_raiz.stl"))
for i, ang in enumerate(angulos, start=1):
    r = definir_malla(out, placa_ruta + "/raiz%d" % i, pts_raiz, (0.95, 0.7, 0.72))
    UsdGeom.Xformable(r).AddRotateZOp().Set(float(ang))

pj = UsdPhysics.PrismaticJoint.Define(out, RAIZ + "/joints/placa_joint")
pj.CreateBody0Rel().SetTargets([base_ruta])
pj.CreateBody1Rel().SetTargets([placa_ruta])
pj.CreateAxisAttr("Z")
pj.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0))
pj.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
pj.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
pj.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
pj.CreateLowerLimitAttr(-CARRERA_ABRE)
pj.CreateUpperLimitAttr(CARRERA_CIERRA)
dj = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
dj.CreateTypeAttr("force")
dj.CreateStiffnessAttr(RIGIDEZ_PLACA)
dj.CreateDampingAttr(AMORT_PLACA)
dj.CreateMaxForceAttr(FUERZA_PLACA)
dj.CreateTargetPositionAttr(0.0)

# puntas de los dedos: giran en el anclaje de la placa fija, seguidoras de la placa (mimic)
pts_punta = leer_stl_binario(os.path.join(V2, "dedo_punta.stl"))
for i, ang in enumerate(angulos, start=1):
    ruta = RAIZ + "/dedo%d" % i
    prim = cuerpo_rigido(out, ruta, masa_punta)
    UsdGeom.Xformable(prim).AddRotateZOp().Set(float(ang))
    m = definir_malla(out, ruta + "/malla", pts_punta, (0.95, 0.7, 0.72))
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
    j.CreateLowerLimitAttr(math.degrees(th_cierra))
    j.CreateUpperLimitAttr(math.degrees(th_abre))
    # theta_dedo = -GANANCIA * d_placa  (la formula del mimic se infirio de la pinza original: q = -gearing*ref - offset)
    aplicar_drive_dedo(j.GetPrim())

out.GetRootLayer().Save()
print("[N] guardado:", SALIDA)

# ---------------- verificacion ----------------
v = Usd.Stage.Open(SALIDA)
print("[N] Variant_Set:", v.GetPrimAtPath("/UF_ROBOT").GetVariantSets().GetVariantSet("Variant_Set").GetVariantSelection())
for prim in v.Traverse():
    ruta = str(prim.GetPath())
    if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
        print("[N] raiz de articulacion:", ruta)
    if "pinza3" in ruta and prim.HasAPI(UsdPhysics.RigidBodyAPI):
        print("[N] cuerpo:", ruta, "masa", round(UsdPhysics.MassAPI(prim).GetMassAttr().Get(), 5))
    if "pinza3" in ruta and prim.IsA(UsdPhysics.Joint):
        print("[N] joint:", ruta, prim.GetTypeName(), "| schemas:", list(prim.GetAppliedSchemas()))
app.close()
