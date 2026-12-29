"""Build the utility knife from verified local DexVerse source assets using usd-core.

Run from any directory. Uses the Public studio, stack blocks table and robot.
"""

import hashlib
from pathlib import Path

import numpy as np
from build_common import layer, physx
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE / "src/revobench"
M = ROOT / "models"
TASK = "slide_utility_knife"
# Scene placement is the published task pose in metres, including 2 mm of clearance.
XYZ = (0.001278030604004837, 0.6002740387811661, 0.824700459785372)
SCALE = 1.3
# Comparable 25 mm OLFA H-1 net weight, minus the original 15.61 g sliding group.
# https://schlemming.de/OLFA-H-1-Utility-Knife-25-mm-Ratchet-Wheel-Lock-Rubber-Cushion
HOUSING_KG = 0.140 - 0.01561
# DexVerse_release b10435dc3483862d4de76711bf2343319456c751, utility knife002.
ASSETS = {
    "model_utility_knife_3.usd": "ff3ba6cf55c918bf42ca3cc028d3b7170e0e074c5f1f2c0720749f0b730ed935",
    "resource/img/b336f18c35440cbc0d11da6c71b7c42f.png": "32531ddeb78e18e8ef633fe1a2ff63410bf92310acc5101681328bb0f4863260",
    "resource/material.usd": "809d644a5e5ceb51d48a8dd6f14a06f36dfd417067aac7faaccfbf7de066224d",
    "resource/v_0/link_default_0.usd": "2e07e4d81e4bbb5d5962315d327339c34fef9bf7f31e9634146c6ea28b8347b0",
}
BODIES = {"E_body_1": "knife", "E_link_blade_2": "slider"}
MESH = {
    k: v
    for k, v in zip(
        ("E_body_1", "E_button_4", "E_blade_3", "E_iron_sheet_5"),
        ("housing", "button", "blade", "spring"),
    )
}


def verified():
    folder = M / "utility_source"
    for name, sha in ASSETS.items():
        path = folder / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Unexpected DexVerse source file: {name}")
    return folder / "model_utility_knife_3.usd"


def reporting_robot():
    stage = layer()
    # Non-destructive session overlays for the robot in Public Manipulation.
    # Detect arm/arm, arm/table and hand/hand contacts even away from the tips.
    robot = Usd.Stage.Open(str(M / "revotron_physics.usdc"))
    for link in robot.GetPrimAtPath("/revotron_bimanual").GetChildren():
        if link.HasAPI(UsdPhysics.RigidBodyAPI):
            physx(stage.OverridePrim(link.GetPath()), "ContactReport", "threshold", 0.0)
    out = stage.GetRootLayer()
    staging = Sdf.Layer.CreateAnonymous()
    staging.TransferContent(out)
    staging.subLayerPaths = ["./revotron_physics.usdc"]
    staging.Export(str(M / "tabletop_revotron_physics.usdc"))


def physics(src):
    stage = layer()
    table = stage.DefinePrim("/Table")
    table.GetReferences().AddReference(str(M / "stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    tool = UsdGeom.Xform.Define(stage, "/tool")
    tool.GetPrim().GetReferences().AddReference(str(src), "/root")
    tool.AddTranslateOp().Set(Gf.Vec3d(*XYZ))
    tool.AddScaleOp().Set(Gf.Vec3f(SCALE))
    for k in BODIES:
        p = stage.GetPrimAtPath("/tool/" + k)
        assert (
            p.HasAPI(UsdPhysics.RigidBodyAPI)
            and not p.GetAttribute("physics:kinematicEnabled").Get()
        )
        # Source was a gravity-off library object. It must rest on the actual Public table.
        p.GetAttribute("physxRigidBody:disableGravity").Set(False)
        physx(p, "ContactReport", "threshold", 0.0)
    # The sliding link includes the steel blade and spring (7900 kg/m³) and
    # polymer button (1000 kg/m³). Preserve their combined PhysX mass frame
    # at 1.3x scale. The centre is link-local, the moments are in kg·m².
    UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath("/tool/E_body_1")).CreateMassAttr(HOUSING_KG)
    slider = UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath("/tool/E_link_blade_2"))
    slider.CreateMassAttr(0.015610622)
    slider.CreateCenterOfMassAttr(Gf.Vec3f(0.0011962894, 0.046312038, -0.0071079894) / SCALE)
    slider.CreateDiagonalInertiaAttr(Gf.Vec3f(2.20237634e-5, 5.3656394e-7, 2.24600806e-5))
    slider.CreatePrincipalAxesAttr(Gf.Quatf(0.99870324, -0.02379798, 0.04476434, -0.00466768))
    for p in stage.Traverse():
        if p.GetPath().HasPrefix("/tool") and p.HasAPI(UsdPhysics.CollisionAPI):
            # Public clearances, no fictitious surface offset.
            physx(p, "Collision", "contactOffset", 0.00025)
            physx(p, "Collision", "restOffset", 0.0)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    for name in ("Table", "tool"):
        spec = out.GetPrimAtPath("/" + name)
        ref = spec.referenceList.GetAddedOrExplicitItems()[0]
        spec.referenceList.explicitItems = [
            Sdf.Reference("./" + Path(ref.assetPath).relative_to(M).as_posix(), ref.primPath)
        ]
    out.Export(str(M / (TASK + "_physics.usdc")))


def visuals(src):
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    # The upstream /Render layer contains Kit-only editor metadata. The
    # composed /root includes all mesh, texture and material overrides.
    source = Usd.Stage.OpenMasked(str(src), Usd.StagePopulationMask([Sdf.Path("/root")]))
    cache = UsdGeom.XformCache()
    sl = source.Flatten()
    dst = stage.GetRootLayer()
    Sdf.CopySpec(sl, "/root/materials", dst, "/World/materials")
    for p in stage.Traverse():
        if p.GetAttribute("inputs:file"):
            a = p.GetAttribute("inputs:file")
            a.Set(Sdf.AssetPath("./utility_source/resource/img/" + Path(a.Get().path).name))
    for name, display in BODIES.items():
        root = UsdGeom.Xform.Define(stage, "/World/Objects/" + display)
        parent = source.GetPrimAtPath("/root/" + name)
        xf = cache.GetLocalToWorldTransform(parent)
        root.AddTranslateOp().Set(Gf.Vec3d(*(XYZ + np.array(xf.ExtractTranslation()) * SCALE)))
        root.AddOrientOp().Set(Gf.Quatf(1.0))
        root.AddScaleOp().Set(Gf.Vec3f(SCALE))
        for p in Usd.PrimRange(parent):
            if not p.IsA(UsdGeom.Mesh):
                continue
            path = root.GetPath().AppendChild(MESH[p.GetParent().GetName()])
            Sdf.CopySpec(sl, p.GetPath(), dst, path)
            mesh = stage.GetPrimAtPath(path)
            for a in mesh.GetAuthoredProperties():
                if (
                    a.GetName()
                    .lower()
                    .startswith(("physx", "physics", "material:binding", "xformop", "semantic"))
                ):
                    mesh.RemoveProperty(a.GetName())
            mesh.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(["MaterialBindingAPI"]))
            UsdGeom.Xformable(mesh).AddTransformOp().Set(
                cache.GetLocalToWorldTransform(p) * xf.GetInverse()
            )
            matname = p.GetRelationship("material:binding").GetTargets()[0].name
            UsdShade.MaterialBindingAPI(mesh).Bind(
                UsdShade.Material.Get(stage, "/World/materials/" + matname)
            )
    dst.Export(str(M / (TASK + ".usdc")))


def scene():
    path = ROOT / "scenes" / (TASK + ".usda")
    stage = layer()
    world = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(world)
    for view, eye, look, f in [
        ("Detail", [-0.234, 1.022, 1.455], [0.0, 0.630, 0.875], 34.0),
        ("SlideDetail", [-0.115, 0.825, 1.217], [0.0, 0.616, 0.844], 33.0),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + view)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(f)
        cam.CreateHorizontalApertureAttr(24.0)
        cam.CreateVerticalApertureAttr(15.0)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(-0.315, 1.17, 1.68),
                "target": Gf.Vec3d(0, 0.62, 0.88),
            },
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference("../models/" + TASK + ".usdc"),
    ]
    out.Export(str(path))


if __name__ == "__main__":
    src = verified()
    reporting_robot()
    physics(src)
    visuals(src)
    scene()
