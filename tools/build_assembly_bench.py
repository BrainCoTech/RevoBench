"""Split the original assembly_v1 USDs into matched viewer and PhysX layers.

Run with usd-core 24.5. Supply the root of a checkout with the prepared
assembly_v1 assets. The result contains no references outside the wheel.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from build_common import MODELS, layer, mm, physx
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

TABLE = Gf.Vec3d(0, 0.6, 0.8225)
MANIFEST = "f9a9deb427d1d734b242c8afb5d7bb5d0fe1f46a1926442e4ee46921b36208f9"


# Linear RGB, metalness and roughness of the exposed surfaces.
FINISHES = {
    "Graphite": ((0.047, 0.067, 0.078), 0.66, 0.32),
    "Anodized": ((0.041, 0.099, 0.106), 0.68, 0.31),
    "Nickel": ((0.55, 0.60, 0.63), 0.82, 0.26),
    "Steel": ((0.27, 0.32, 0.36), 0.76, 0.30),
    "Brass": ((0.70, 0.40, 0.135), 0.80, 0.27),
    "Bronze": ((0.46, 0.225, 0.075), 0.74, 0.32),
    "Insulator": ((0.018, 0.027, 0.033), 0.08, 0.42),
    "Grip": ((0.034, 0.145, 0.147), 0.25, 0.32),
}


# One strip per finish. The web-sector U coordinate measures radial
# distance, so the tool marks are continuous across adjacent sectors.
SURFACES = ("Graphite", "Anodized", "Steel", "Brass", "Grip")


def grain():
    rng = np.random.default_rng(42)
    width, height = 2048, 64
    u = np.arange(width) / width
    strips = []
    for name in SURFACES:
        noise = rng.normal(1, 0.075, width)
        if name in ("Brass", "Steel"):
            # Lathe passes, polished lands and two narrow scribed rings.
            noise += 0.045 * np.cos(380 * u)
            noise[(u > 0.19) & (u < 0.84)] *= 0.76
            for radius in (0.16, 0.88):
                noise[np.abs(u - radius) < 0.013] *= 0.32
                noise[np.abs(u - radius - 0.017) < 0.006] *= 1.5
        elif name == "Grip":
            noise *= 0.90 + 0.1 * np.cos(36 * math.pi * u)
        rgb = np.asarray(FINISHES[name][0])
        pixels = rng.normal(noise, 0.025, (height, width))
        strips.append(pixels[..., None] * rgb)
    pixels = np.uint8(255 * np.clip(np.vstack(strips[::-1]), 0, 1))
    Image.fromarray(pixels).save(MODELS.parent / "textures/assembly_bench.png")


def finishes(stage):
    grain()
    result = {}
    for name, (rgb, metal, rough) in FINISHES.items():
        path = f"/World/Finishes/{name}"
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
        color.Set(Gf.Vec3f(*rgb))
        if name in SURFACES:
            t = Sdf.ValueTypeNames
            reader = UsdShade.Shader.Define(stage, path + "/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", t.String).Set("st")
            tex = UsdShade.Shader.Define(stage, path + "/Grain")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", t.Asset).Set(Sdf.AssetPath("../textures/assembly_bench.png"))
            tex.CreateInput("sourceColorSpace", t.Token).Set("raw")
            tex.CreateInput("st", t.Float2).ConnectToSource(reader.CreateOutput("result", t.Float2))
            color.ConnectToSource(tex.CreateOutput("rgb", t.Float3))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        mat.CreateSurfaceOutput().ConnectToSource(
            shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )
        result[name] = mat
    return result


def loft(rings):
    """Join counterclockwise sections, in mm, with outward facing normals."""
    n = len(rings[0])
    points = [point for ring in rings for point in ring]
    faces = [list(reversed(range(n)))]
    for base in range(0, len(points) - n, n):
        for i in range(n):
            a, b = base + i, base + (i + 1) % n
            faces.append([a, b, b + n, a + n])
    faces.append(list(range(len(points) - n, len(points))))
    return points, faces


def milled(size, edge, corner=None):
    x, y, z = (v / 2 for v in size)
    r = corner or edge * 1.35
    outline = [
        (-x + r, -y),
        (x - r, -y),
        (x, -y + r),
        (x, y - r),
        (x - r, y),
        (-x + r, y),
        (-x, y - r),
        (-x, -y + r),
    ]
    return loft(
        [
            [(u * (1 - inset / x), v * (1 - inset / y), h) for u, v in outline]
            for h, inset in [(-z, edge), (edge - z, 0), (z - edge, 0), (z, edge)]
        ]
    )


def hub_sector(radius, center, half_height):
    # One of 32 radial sectors. The inside bevel eases the bore over the shaft.
    def ring(z, bevel):
        inside, outside = 6.8 + bevel, radius - bevel
        return [
            (r - center, sign * r * math.tan(math.pi / 32), z)
            for r, sign in [(inside, -1), (outside, -1), (outside, 1), (inside, 1)]
        ]

    h = half_height
    return loft([ring(-h, 0.7), ring(0.7 - h, 0), ring(h - 0.7, 0), ring(h, 0.7)])


def turned(radius, height, bevel):
    angles = [math.tau * i / 32 for i in range(32)]
    h = height / 2
    return loft(
        [
            [(r * math.cos(a), r * math.sin(a), z) for a in angles]
            for z, r in [(-h, radius), (h - bevel, radius), (h, radius - bevel)]
        ]
    )


def mesh(prim, geometry):
    """Use the same convex solid, including its edge breaks, in both layers."""
    points, faces = geometry
    scale = prim.GetAttribute("xformOp:scale").Get() or (1, 1, 1)
    points = [Gf.Vec3f(*(v / (1000 * s) for v, s in zip(p, scale))) for p in points]
    for key in ("size", "radius", "height", "axis", "extent"):
        prim.RemoveProperty(key)
    prim.SetTypeName("Mesh")
    shape = UsdGeom.Mesh(prim)
    shape.CreatePointsAttr(points)
    shape.CreateFaceVertexCountsAttr([len(f) for f in faces])
    shape.CreateFaceVertexIndicesAttr([v for face in faces for v in face])
    shape.CreateSubdivisionSchemeAttr("none")
    shape.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")


def base_parts():
    # Machined work zones separated by flush, narrow stainless strips.
    for name, lo, hi, finish in [
        ("NutBed", -248, -162, "Graphite"),
        ("LineL", -162, -160, "Nickel"),
        ("GearBed", -160, 147, "Anodized"),
        ("LineR", 147, 149, "Nickel"),
        ("PlugBed", 149, 248, "Graphite"),
    ]:
        yield name, ((lo + hi) / 2, 0, 6), milled((hi - lo, 290, 12), 0.35), finish
    for i, x in enumerate((-264, 264)):
        yield f"Rail{i}", (x, 0, 6), milled((32, 226, 12), 1.2, 2), "Nickel"
        for j, y in enumerate((-129, 129)):
            # Actual through holes. Each annular sector has a 45 degree countersink.
            def section(angle, radius, z):
                u, v = math.cos(angle), math.sin(angle)
                edge = 16 / max(abs(u), abs(v))
                return [(r * u, r * v, z) for r in (radius, edge)]

            for k in range(16):
                a, b = k * math.pi / 8, (k + 1) * math.pi / 8
                rings = [
                    section(a, r, z) + section(b, r, z)[::-1]
                    for r, z in [(4.5, -6), (4.5, 3.5), (7, 6)]
                ]
                yield f"Mount{i}{j}_{k}", (x, y, 6), loft(rings), "Nickel"


def machine(view, sim):
    mats = finishes(view)

    def finish(p, name):
        UsdGeom.Gprim(p).CreateDisplayColorAttr().Set([FINISHES[name][0]])
        if name in SURFACES and p.IsA(UsdGeom.Mesh):
            xy = np.asarray(UsdGeom.Mesh(p).GetPointsAttr().Get())[:, :2]
            uv = (xy - xy.min(0)) / np.ptp(xy, axis=0)
            if name in ("Graphite", "Anodized"):
                uv = uv[:, ::-1].copy()
            uv[:, 0] = 0.005 + uv[:, 0] * 0.99
            uv[:, 1] = (SURFACES.index(name) + 0.2 + 0.6 * uv[:, 1]) / len(SURFACES)
            UsdGeom.PrimvarsAPI(p).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            ).Set([Gf.Vec2f(*v) for v in uv.tolist()])
        UsdShade.MaterialBindingAPI.Apply(p).Bind(mats[name])

    for body in list(view.GetPrimAtPath("/World/Objects").GetChildren()):
        name = body.GetName()
        source = sim.GetPrimAtPath("/" + name)
        if name == "plug":
            # The flat nose starts seated on the 12 mm plate.
            for root in (source, body):
                root.GetAttribute("xformOp:translate").Set(mm((205, 472, 834.5)))
        for part in list(body.GetChildren()):
            kind = part.GetName().split("_")[0]
            rigid = source.GetChild(part.GetName())
            if not rigid:
                view.RemovePrim(part.GetPath())
                continue
            if kind == "plate":
                for label, center, geometry, surface in base_parts():
                    for old in (part, rigid):
                        path = old.GetParent().GetPath().AppendChild(label)
                        layer = old.GetStage().GetRootLayer()
                        Sdf.CopySpec(layer, old.GetPath(), layer, path)
                        new = old.GetStage().GetPrimAtPath(path)
                        new.GetAttribute("xformOp:translate").Set(mm(center))
                        new.GetAttribute("xformOp:scale").Set(Gf.Vec3f(1))
                        mesh(new, geometry)
                        if old == part:
                            finish(new, surface)
                sim.RemovePrim(rigid.GetPath())
                view.RemovePrim(part.GetPath())
                continue
            shape = None
            surface = "Nickel"
            if kind in ("web", "tooth"):
                surface = "Brass" if name == "gear40" else "Steel"
                size = [v * 1000 for v in part.GetAttribute("xformOp:scale").Get()]
                if kind == "web":
                    center = 2 + int(name[4:]) / 2
                    shape = hub_sector(center + size[0] / 2, center, size[2] / 2)
                else:
                    # Give the three meshing tooth sets matching backlash
                    # and chamfer both ends for axial insertion.
                    size[1] = 2.25
                    shape = milled(size, 0.72, 0.25)
                    surface = "Bronze" if name == "gear40" else "Nickel"
            elif kind == "axle":
                shape = turned(6, 22, 1.2)
            elif kind == "flat":
                surface = "Bronze"
            elif kind in ("side", "lip", "back", "key", "nose", "grip"):
                size = [v * 1000 for v in part.GetAttribute("xformOp:scale").Get()]
                if name == "plug" and kind == "key":
                    # Stop the polarising rib short of the flat bearing surface.
                    size[2] -= 1.2
                shape = milled(size, 1.35 if kind == "grip" else 0.55)
                surface = {"grip": "Grip", "nose": "Nickel", "key": "Bronze"}.get(kind, "Insulator")
            if shape:
                mesh(part, shape)
                mesh(rigid, shape)
            finish(part, surface)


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
        UsdShade.MaterialBindingAPI.Apply(part).Bind(material, materialPurpose="physics")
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
    machine(view, sim)
    view.GetRootLayer().Export(str(MODELS / "assembly_bench.usdc"))

    # Author the relative table reference after composition, as the anonymous
    # build layer itself has no package directory from which to resolve it.
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    table.SetInfo("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhysxContactReportAPI"]))
    Sdf.AttributeSpec(table, "physxContactReport:threshold", Sdf.ValueTypeNames.Float).default = 0.0
    out.Export(str(MODELS / "assembly_bench_physics.usdc"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    main(parser.parse_args().source_root.resolve())
