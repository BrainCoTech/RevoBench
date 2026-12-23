"""Split the original assembly_v1 USDs into matched viewer and PhysX layers.

Run with usd-core 24.5. Supply the root of a checkout with the prepared
assembly_v1 assets. The result contains no references outside the wheel.
"""

import argparse
import hashlib
import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"
TABLE = Gf.Vec3d(0, 0.6, 0.8225)
MANIFEST = "f9a9deb427d1d734b242c8afb5d7bb5d0fe1f46a1926442e4ee46921b36208f9"


def layer():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


def physx(prim, api, field, value):
    prim.AddAppliedSchema("Physx" + api + "API")
    prim.CreateAttribute(
        f"physx{api}:{field}", Sdf.ValueTypeNames.Float, custom=False
    ).Set(value)


def import_part(stage, src, dst, pose, material=None):
    # Copying specs also remaps the shader connections and the fixture's anchor.
    if not Sdf.CopySpec(src, "/" + src.defaultPrim, stage.GetRootLayer(), dst):
        raise ValueError(f"Missing part {src.defaultPrim}")
    root = stage.GetPrimAtPath(dst)
    xform = UsdGeom.Xformable(root)
    xform.AddTranslateOp().Set(TABLE + Gf.Vec3d(*pose["xyz"]))
    rot = Gf.Rotation(Gf.Vec3d.ZAxis(), pose.get("yaw_deg", 0))
    xform.AddOrientOp().Set(Gf.Quatf(rot.GetQuat()))
    if material is None:
        root.ClearMetadata("apiSchemas")
        root.RemoveProperty("physics:mass")
        root.RemoveProperty("physics:kinematicEnabled")
        for part in root.GetChildren():
            if part.IsA(UsdPhysics.Joint):
                stage.RemovePrim(part.GetPath())
            elif part.IsA(UsdGeom.Gprim):
                part.ClearMetadata("apiSchemas")
                UsdShade.MaterialBindingAPI.Apply(part)
        return

    physx(root, "ContactReport", "threshold", 0.0)
    physx(root, "RigidBody", "sleepThreshold", 0.0)
    for part in root.GetChildren():
        if part.IsA(UsdPhysics.Joint):
            continue
        if not part.HasAPI(UsdPhysics.CollisionAPI):
            stage.RemovePrim(part.GetPath())
            continue
        part.RemoveProperty("primvars:displayColor")
        part.RemoveProperty("material:binding")
        UsdShade.MaterialBindingAPI.Apply(part).Bind(
            material, materialPurpose="physics"
        )
        # Two offsets together must remain below the thread's radial clearance.
        physx(part, "Collision", "contactOffset", 0.0001)
        physx(part, "Collision", "restOffset", 0.0)


def main(root):
    manifest = (root / "configs/assets/assembly_v1_manifest.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("Expected the pinned scene.assembly.v1 manifest")
    for filename, expected in json.loads(manifest)["files"].items():
        if hashlib.sha256((root / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source hash mismatch for {filename}")

    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    material = UsdShade.Material.Define(sim, "/AssemblySurface")
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(1.0)
    friction.CreateDynamicFrictionAttr(1.0)
    friction.CreateRestitutionAttr(0.0)
    layout = json.loads((root / "configs/scenes/assembly_v1.json").read_text())
    for name, item in layout["objects"].items():
        src = Sdf.Layer.FindOrOpen(str(root / f"assets/scenes/assembly_v1/{name}.usda"))
        import_part(view, src, "/World/Objects/" + name, item["pose"])
        import_part(sim, src, "/" + name, item["pose"], material)
    view.GetRootLayer().Export(str(MODELS / "assembly_bench.usdc"))

    # Author the relative table reference after composition, as the anonymous
    # build layer itself has no package directory from which to resolve it.
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    table.SetInfo(
        "apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"])
    )
    Sdf.AttributeSpec(
        table, "physxContactReport:threshold", Sdf.ValueTypeNames.Float
    ).default = 0.0
    out.Export(str(MODELS / "assembly_bench_physics.usdc"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    main(parser.parse_args().source_root.resolve())
