"""Build a one-piece turned pin and kitchen sponge from the upstream Objects folder."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.interpolate import LinearNDInterpolator

from revobench.tabletop.verify_roller_sponge import (
    BARREL,
    BODIES,
    FOAM,
    GRIP,
    HALF_BARREL,
    HANDLE,
    HEIGHT,
    MASSES,
    MODELS,
    ORIGIN,
    PARK,
    RADIUS,
    SPAN,
    TASK,
    WIDTH,
)

ROOT = MODELS.parent
SOURCES = {
    "205_roller/base2.glb": "30918d63fc00b6b9ab326f3eb0093b53484837bace42e68c4a7b1a12a05507b4",
    "026_sponge/textured.obj": "1af5c8a8da382ee1f437320c9717e0b27ecf31a5354a578206e5dd10da172867",
    "026_sponge/texture_map.png": "6142ea452b074fa976ed29e0836af0e1ba2216720d483fe9efaa529c78a001f5",
}
END = 160 - HANDLE
GRIP_START = 60.0


def surface_radius(x):
    """Lathe profile, including a small fillet where the shoulder meets the grip."""
    shoulder = np.sqrt(np.maximum(0, RADIUS**2 - np.maximum(0, x - HALF_BARREL) ** 2))
    handle = np.sqrt(np.maximum(0, HANDLE**2 - np.maximum(0, x - END) ** 2))
    fillet = np.maximum(0, 1 - abs(shoulder - handle)) ** 2 / 4
    return np.maximum(shoulder, handle) + np.where(x < END, fillet, 0)


def wood_finish(pin, points):
    """Bake the turned pin's grain and fine, asymmetric burn marks in its native UVs."""
    albedo = np.asarray(pin.visual.material.baseColorTexture)
    h, w = albedo.shape[:2]
    # Each atlas island maps back to the scan's surface, in mm. Evaluate the
    # same grain across UV seams, working in strips to bound memory use.
    surface = LinearNDInterpolator(pin.visual.uv, points, fill_value=0)
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    for j in range(0, h, 64):
        row, col = np.mgrid[j : j + 64, :w]
        x, y, z = surface((col + 0.5) / w, 1 - (row + 0.5) / h).transpose(2, 0, 1)
        radius = np.hypot(y + 36 + 0.05 * x, z - 11 + 1.4 * np.sin(x / 38))
        grain = radius + 0.11 * np.sin(1.7 * radius + x / 12) + 0.04 * np.cos(x / 4 + z)
        rings = 2.35 * grain + 0.9 * np.sin(0.72 * grain)
        latewood = np.maximum(0, np.cos(rings)) ** 9
        fibres = np.sin(13 * grain + np.sin(z + x / 3)) + np.cos(8 * grain + y)
        shade = 0.94 + 0.03 * fibres - 0.13 * latewood + 0.025 * np.sin(rings)
        color = albedo[j : j + 64, :, :3] * [0.98, 0.91, 0.81]
        color *= shade[..., None]
        a = np.arctan2(z, y)
        main = (abs(a - 0.55) < 0.057) & (abs(x) < 40)
        double = ((abs(a - 2.42) < 0.033) | (abs(a - 2.57) < 0.025)) & (abs(x) < 34)
        short = (abs(a + 2.05) < 0.048) & (abs(x) < 40)
        rims = (abs(abs(x) - 45) < 0.65) | (abs(abs(x) - 47) < 0.35)
        color[main | double | short | rims] *= [0.61, 0.46, 0.36]
        rgb[j : j + 64] = color.clip(0, 255)
    Image.fromarray(rgb).save(ROOT / "textures" / f"{TASK}_pin.png")


def scans(folder):
    for name, digest in SOURCES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected source {name}")
    glb, obj, atlas = (folder / file for file in SOURCES)
    (pin,) = trimesh.load(glb, force="scene", process=False).dump()
    # Re-turn the out-of-round scan and round off the end grain. Keep its
    # original faces, UV seams and wood atlas, including both end caps.
    v = (pin.vertices - pin.bounds.mean(0)) * (320 / pin.extents[0])
    x = np.abs(v[:, 0])
    radial = np.linalg.norm(v[:, 1:], axis=1)
    cap = x > END
    x[cap] = END + HANDLE * np.sin(np.arctan2(x[cap] - END, radial[cap]))
    v[:, 0] = np.copysign(x, v[:, 0])
    v[:, 1:] *= (surface_radius(x) / radial)[:, None]
    wood_finish(pin, v)

    (sponge,) = trimesh.load(obj, force="scene", process=False).dump()
    # Oriented bounding box of 026_sponge. Use the scanned surface as-is.
    t = sponge.bounding_box_oriented.primitive.transform
    p = (sponge.vertices - t[:3, 3]) @ t[:3, :3] * 1000
    p = p[:, [1, 2, 0]] * [1, -1, -1]
    np.testing.assert_allclose(np.ptp(p, axis=0), [WIDTH, SPAN, HEIGHT], atol=0.001)
    (ROOT / "textures" / f"{TASK}_sponge.png").write_bytes(atlas.read_bytes())
    return [(pin, v), (sponge, p)]


def finish(stage, name, scan, prim):
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
    ).Set(Vt.Vec2fArray.FromNumpy(scan.visual.uv.astype("f")))

    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        0.48 if name == "pin" else 0.85
    )
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Atlas")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(f"../textures/{TASK}_{name}.png")
    )
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def physical_shape(stage, path, name, mass):
    prim = stage.GetPrimAtPath(path)
    body = UsdPhysics.RigidBodyAPI.Apply(prim)
    body.CreateRigidBodyEnabledAttr(True)
    body.CreateKinematicEnabledAttr(False)
    inertia = UsdPhysics.MassAPI.Apply(prim)
    inertia.CreateMassAttr(mass)
    prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(
        False
    )
    physx(prim, "RigidBody", "sleepThreshold", 0.0)
    physx(prim, "ContactReport", "threshold", 0.0)

    def bind(shape, mat):
        UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
        physx(shape, "Collision", "contactOffset", 0.00025)
        physx(shape, "Collision", "restOffset", 0.0)
        UsdShade.MaterialBindingAPI.Apply(shape).Bind(mat, materialPurpose="physics")

    if name == "sponge":
        foam = UsdGeom.Cube.Define(stage, path + "/foam")
        foam.CreateSizeAttr(1)
        foam.AddScaleOp().Set(Gf.Vec3f(WIDTH / 1000, SPAN / 1000, HEIGHT / 1000))
        bind(foam.GetPrim(), physics_material(stage, "/Foam", *FOAM[:2]))
        return

    # Integrate the solid of revolution once, excluding collider overlap.
    x = np.linspace(0, 160, 16001)
    r2 = surface_radius(x) ** 2
    axial = np.average(0.5 * r2, weights=r2)
    transverse = np.average(0.25 * r2 + x**2, weights=r2)
    inertia.CreateCenterOfMassAttr(Gf.Vec3f(0))
    inertia.CreatePrincipalAxesAttr(Gf.Quatf(1))
    inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(axial, transverse, transverse) * (mass * 1e-6))
    wood = physics_material(stage, "/Wood", *BARREL[:2])
    wax = physics_material(stage, "/Wax", *GRIP[:2])
    wax.GetPrim().AddAppliedSchema("PhysxMaterialAPI")
    wax.GetPrim().CreateAttribute(
        "physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token, False
    ).Set("min")

    def section(label, radius, start, end, mat):
        cap = UsdGeom.Capsule.Define(stage, path + "/" + label)
        cap.CreateAxisAttr("X")
        cap.CreateRadiusAttr(radius / 1000)
        cap.CreateHeightAttr((end - start) / 1000)
        cap.AddTranslateOp().Set(Gf.Vec3d((start + end) / 2000, 0, 0))
        bind(cap.GetPrim(), mat)

    section("barrel", RADIUS, -HALF_BARREL, HALF_BARREL, wood)
    section("left", HANDLE, -END, -GRIP_START, wax)
    section("right", HANDLE, GRIP_START, END, wax)


def build(physical, items=None):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, name in enumerate(BODIES):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        y, z = (PARK, RADIUS) if i == 0 else (0, HEIGHT / 2)
        xyz = Gf.Vec3d(*(ORIGIN + np.array([0, y, z + 0.1]) * 0.001))
        if physical:
            obj.AddTranslateOp().Set(xyz)
            obj.AddOrientOp().Set(Gf.Quatf(1))
            physical_shape(stage, path, name, MASSES[i])
        else:
            obj.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(xyz))
            scan, points = items[i]
            visual = mesh(stage, path + "/scan", points, scan.faces)
            finish(stage, name, scan, visual)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physical:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    out.Export(str(MODELS / (TASK + ("_physics" if physical else "") + ".usdc")))


def scene():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    views = [
        ("Overview", [0.49, 1.86, 1.82], [0, 0.26, 1.12], 21),
        ("Detail", [0.12, 1.17, 1.39], [0, 0.435, 0.92], 25),
        ("Profile", [1.62, 0.64, 1.31], [0, 0.23, 1.09], 24),
        ("Contact", [0.14, 0.93, 0.98], [0, 0.485, 0.864], 46),
        ("Hands", [-0.37, 0.93, 1.32], [0, 0.456, 0.92], 28),
    ]
    for name, eye, look, lens in views:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(lens)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(*views[1][1]),
                "target": Gf.Vec3d(*views[1][2]),
            },
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference(f"../models/{TASK}.usdc"),
    ]
    path = ROOT / "scenes" / f"{TASK}.usda"
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", type=Path)
    build(False, scans(parser.parse_args().objects))
    build(True)
    scene()
