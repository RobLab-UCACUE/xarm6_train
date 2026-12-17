"""Lee del USD de la pinza los parametros fisicos de placa_joint y dedos (solo lectura, sin GPU, sin Isaac Sim).

Uso:
  cd ~/IsaacLab && ./isaaclab.sh -p ~/xarm6_lab/diagnostico/diagnostico_actuador_placa.py --usd ~/xarm6_lab/assets/xarm6_pinza3_v2.usd
"""
import argparse
import os
import sys

try:
    from pxr import Usd, UsdPhysics
except Exception as e:  # noqa: BLE001
    print(f"[D] ERROR: no se pudo importar pxr: {e}")
    sys.exit(1)

PALABRAS = ("drive", "limit", "velocity", "friction", "armature", "damping", "stiffness", "maxforce", "axis", "body0", "body1")


def mostrar_prim(prim):
    print(f"[D] {prim.GetPath()}  tipo={prim.GetTypeName()}")
    for attr in prim.GetAttributes():
        n = attr.GetName()
        if any(p in n.lower() for p in PALABRAS):
            print(f"[D]    {n} = {attr.Get()}")
    for rel in prim.GetRelationships():
        n = rel.GetName()
        if "body" in n.lower():
            print(f"[D]    {n} -> {[str(t) for t in rel.GetTargets()]}")


def masa_cuerpo(stage, ruta):
    prim = stage.GetPrimAtPath(ruta)
    if not prim or not prim.IsValid():
        return None
    a = prim.GetAttribute("physics:mass")
    return a.Get() if a and a.IsValid() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", default=os.path.expanduser("~/xarm6_lab/assets/xarm6_pinza3_v2.usd"))
    ap.add_argument("--nombres", default="placa_joint,dedo1_joint,dedo2_joint,dedo3_joint")
    args = ap.parse_args()

    stage = Usd.Stage.Open(args.usd)
    if stage is None:
        print(f"[D] ERROR: no se pudo abrir {args.usd}")
        sys.exit(1)
    print(f"[D] abierto: {args.usd}  metersPerUnit={UsdPhysics.GetStageMetersPerUnit(stage) if hasattr(UsdPhysics, 'GetStageMetersPerUnit') else 'n/d'}")
    nombres = [n.strip() for n in args.nombres.split(",") if n.strip()]
    hallados = {n: 0 for n in nombres}
    for prim in stage.Traverse():
        nombre = prim.GetName()
        if nombre in nombres:
            hallados[nombre] += 1
            mostrar_prim(prim)
            for relname in ("physics:body0", "physics:body1"):
                rel = prim.GetRelationship(relname)
                if rel and rel.IsValid():
                    for t in rel.GetTargets():
                        print(f"[D]    masa de {t} = {masa_cuerpo(stage, t)}")
    for n, c in hallados.items():
        if c == 0:
            print(f"[D] AVISO: no se encontro ningun prim llamado {n}")


if __name__ == "__main__":
    main()
