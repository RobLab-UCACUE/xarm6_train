"""Alarga 14 mm hacia arriba la punta de cada dedo para que no quede hueco con la raiz."""
import os
import numpy as np
from pxr import Usd, UsdGeom, Vt, Gf, Sdf

RUTA = os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2.usd")
VERTS = np.array([[0.03418, -0.01017, 0.127], [0.03418, -0.01017, 0.141], [0.03418, 0.00991, 0.127],
                  [0.03418, 0.00991, 0.141], [0.06623, -0.01017, 0.127], [0.06623, -0.01017, 0.141],
                  [0.06623, 0.00991, 0.127], [0.06623, 0.00991, 0.141]], dtype=np.float32)
CARAS = np.array([[1, 3, 0], [4, 1, 0], [0, 3, 2], [2, 4, 0], [1, 7, 3], [5, 1, 4], [5, 7, 1], [3, 7, 2],
                  [6, 4, 2], [2, 7, 6], [6, 5, 4], [7, 5, 6]], dtype=np.int32)

st = Usd.Stage.Open(RUTA)
for i in (1, 2, 3):
    prim = st.GetPrimAtPath(f"/UF_ROBOT/pinza3/dedo{i}/malla")
    m = UsdGeom.Mesh(prim)
    marca = prim.GetAttribute("solape_extension")
    if marca and marca.Get():
        print("dedo", i, "ya tenia la extension, no se repite")
        continue
    pts = np.array(m.GetPointsAttr().Get(), dtype=np.float32)
    cnt = np.array(m.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    idx = np.array(m.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    n0 = len(pts)
    m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(np.vstack([pts, VERTS])))
    m.GetFaceVertexCountsAttr().Set(Vt.IntArray.FromNumpy(np.concatenate([cnt, np.full(len(CARAS), 3, dtype=np.int32)])))
    m.GetFaceVertexIndicesAttr().Set(Vt.IntArray.FromNumpy(np.concatenate([idx, (CARAS + n0).reshape(-1)])))
    todos = np.vstack([pts, VERTS])
    m.GetExtentAttr().Set([Gf.Vec3f(*[float(x) for x in todos.min(0)]), Gf.Vec3f(*[float(x) for x in todos.max(0)])])
    prim.CreateAttribute("solape_extension", Sdf.ValueTypeNames.Bool).Set(True)
    print("dedo", i, "puntos", n0, "->", n0 + 8, "| triangulos", len(cnt), "->", len(cnt) + 12,
          "| z min", round(float(todos[:, 2].min()), 4), "z max", round(float(todos[:, 2].max()), 4))
st.GetRootLayer().Save()
