"""Lee un STEP grande: arbol del ensamble, cajas envolventes por pieza (mm, aprox.), resumen por grupos. Solo lectura."""
import json
import sys
import time
from collections import defaultdict

from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFApp import XCAFApp_Application
from OCP.TCollection import TCollection_ExtendedString
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.TDF import TDF_Label
from OCP.collections import Sequence_TDF_Label as TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.Bnd import Bnd_Box
from OCP.BRepBndLib import BRepBndLib
from OCP.TopLoc import TopLoc_Location

ruta = sys.argv[1]
salida = sys.argv[2]
t0 = time.time()
app = XCAFApp_Application.GetApplication_s()
doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
app.InitDocument(doc)
rd = STEPCAFControl_Reader()
rd.SetNameMode(True)
print("[S] lectura:", rd.ReadFile(ruta), f"({time.time() - t0:.0f} s)")
rd.Transfer(doc)
print(f"[S] transferido ({time.time() - t0:.0f} s)")
shape_tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())


def nombre(lab):
    a = TDataStd_Name()
    if lab.FindAttribute(TDataStd_Name.GetID_s(), a):
        return a.Get().ToExtString()
    return "?"


hojas = []


def recorrer(lab, loc, camino):
    n = nombre(lab)
    if shape_tool.IsAssembly_s(lab):
        comps = TDF_LabelSequence()
        shape_tool.GetComponents_s(lab, comps)
        for i in range(1, comps.Length() + 1):
            c = comps.Value(i)
            ref = TDF_Label()
            if shape_tool.GetReferredShape_s(c, ref):
                recorrer(ref, loc.Multiplied(shape_tool.GetLocation_s(c)), camino + [n])
    else:
        sh = shape_tool.GetShape_s(lab).Moved(loc)
        b = Bnd_Box()
        BRepBndLib.Add_s(sh, b, False)
        if b.IsVoid():
            return
        hojas.append({"nombre": n, "camino": camino,
                      "min": [b.CornerMin().X(), b.CornerMin().Y(), b.CornerMin().Z()],
                      "max": [b.CornerMax().X(), b.CornerMax().Y(), b.CornerMax().Z()]})


raices = TDF_LabelSequence()
shape_tool.GetFreeShapes(raices)
print("[S] raices:", raices.Length())
for i in range(1, raices.Length() + 1):
    recorrer(raices.Value(i), TopLoc_Location(), [])
print(f"[S] piezas hoja: {len(hojas)} ({time.time() - t0:.0f} s)")
json.dump(hojas, open(salida, "w"))
print("[S] guardado:", salida)

mn = [min(h["min"][k] for h in hojas) for k in range(3)]
mx = [max(h["max"][k] for h in hojas) for k in range(3)]
print("[S] caja total (mm) min", [round(v) for v in mn], "max", [round(v) for v in mx], "tamano", [round(mx[k] - mn[k]) for k in range(3)])

grupos = defaultdict(list)
for h in hojas:
    clave = " / ".join(h["camino"][:3]) if h["camino"] else h["nombre"]
    grupos[clave].append(h)
print(f"[S] grupos (primeros 3 niveles del arbol): {len(grupos)}")
for clave, hs in sorted(grupos.items(), key=lambda kv: -len(kv[1]))[:40]:
    gmn = [min(h["min"][k] for h in hs) for k in range(3)]
    gmx = [max(h["max"][k] for h in hs) for k in range(3)]
    print(f"[G] {len(hs):5d} piezas | {clave[:70]:<70} | min {[round(v) for v in gmn]} max {[round(v) for v in gmx]}")


def vol(h):
    return (h["max"][0] - h["min"][0]) * (h["max"][1] - h["min"][1]) * (h["max"][2] - h["min"][2])


print("[S] 20 piezas con la caja mas grande (mm):")
for h in sorted(hojas, key=vol, reverse=True)[:20]:
    print(f"[B] {h['nombre'][:40]:<40} | tamano {[round(h['max'][k] - h['min'][k]) for k in range(3)]} | min {[round(v) for v in h['min']]} | camino {'/'.join(h['camino'][:3])[:50]}")
