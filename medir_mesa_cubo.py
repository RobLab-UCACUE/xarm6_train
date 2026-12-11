"""Mide la mesa SeattleLab y el DexCube del paquete 6.0 cargados en Isaac Lab (sin robot, sin entrenar)."""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Medicion de mesa y DexCube")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.usd
from pxr import Usd, UsdGeom, UsdPhysics

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationContext
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

MESA = f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd"
CUBO = f"{ISAAC_NUCLEUS_DIR}/Props/Blocks/DexCube/dex_cube_instanceable.usd"


def informe(stage, ruta):
    prim = stage.GetPrimAtPath(ruta)
    if not prim.IsValid():
        print(f"[M] {ruta}: prim NO valido")
        return
    print(f"[M] === {ruta} (tipo {prim.GetTypeName()}) ===")
    for etiqueta, usos in (
        ("visual", [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]),
        ("todo", [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]),
    ):
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), usos)
        r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        mn, mx = r.GetMin(), r.GetMax()
        print(
            f"[M]   caja_{etiqueta}: min=({mn[0]:.4f}, {mn[1]:.4f}, {mn[2]:.4f}) max=({mx[0]:.4f}, {mx[1]:.4f}, {mx[2]:.4f})"
            f" | tamano=({mx[0]-mn[0]:.4f}, {mx[1]-mn[1]:.4f}, {mx[2]-mn[2]:.4f})"
        )
    print("[M]   hijos directos:", [(c.GetName(), c.GetTypeName()) for c in prim.GetChildren()])
    n = 0
    for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        rb, co = p.HasAPI(UsdPhysics.RigidBodyAPI), p.HasAPI(UsdPhysics.CollisionAPI)
        if rb or co:
            print(f"[M]   {p.GetPath()} | RigidBodyAPI={rb} | CollisionAPI={co}")
            n += 1
            if n >= 12:
                print("[M]   (mas prims omitidos)")
                break


def main():
    sim = SimulationContext(sim_utils.SimulationCfg(device=args_cli.device))
    sim_utils.UsdFileCfg(usd_path=MESA).func("/World/Mesa", sim_utils.UsdFileCfg(usd_path=MESA))
    sim_utils.UsdFileCfg(usd_path=CUBO).func("/World/DexCube", sim_utils.UsdFileCfg(usd_path=CUBO))
    sim_utils.UsdFileCfg(usd_path=CUBO, scale=(0.8, 0.8, 0.8)).func(
        "/World/DexCube08", sim_utils.UsdFileCfg(usd_path=CUBO, scale=(0.8, 0.8, 0.8))
    )
    sim.reset()
    stage = omni.usd.get_context().get_stage()
    print("\n[M] === medicion de mesa y DexCube (sin trasladar ni rotar; z no cambia con giro en z) ===")
    for ruta in ("/World/Mesa", "/World/DexCube", "/World/DexCube08"):
        informe(stage, ruta)
    print("[M] === fin ===")


if __name__ == "__main__":
    main()
    simulation_app.close()
