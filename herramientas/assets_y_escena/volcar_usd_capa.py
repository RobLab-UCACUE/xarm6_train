import argparse, hashlib
from isaaclab.app import AppLauncher
p = argparse.ArgumentParser()
p.add_argument("usd"); p.add_argument("out")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args(); args.headless = True
app = AppLauncher(args).app
from pxr import Sdf
layer = Sdf.Layer.FindOrOpen(args.usd)
L = []
def resumen(v):
    if hasattr(v, "__len__") and not isinstance(v, str) and len(v) > 8:
        return "arr%d:%s" % (len(v), hashlib.md5(str(list(v)).encode()).hexdigest()[:8])
    return repr(v)
def visita(s):
    L.append("PRIM %s type=%s api=%s var=%s" % (s.path, s.typeName, s.GetInfo("apiSchemas") if s.HasInfo("apiSchemas") else None, dict(s.variantSelections)))
    for a in sorted(s.attributes, key=lambda x: x.name):
        L.append("  ATTR %s = %s" % (a.name, resumen(a.default)))
    for r in sorted(s.relationships, key=lambda x: x.name):
        L.append("  REL %s -> %s" % (r.name, list(r.targetPathList.GetAddedOrExplicitItems())))
    for c in s.nameChildren:
        visita(c)
visita(layer.GetPrimAtPath("/UF_ROBOT"))
open(args.out, "w").write("\n".join(L) + "\n")
print("[V] lineas:", len(L), "->", args.out)
app.close()
