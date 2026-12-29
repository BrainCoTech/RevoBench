"""Build a one-piece turned pin and kitchen sponge from the upstream Objects folder."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import gaussian_filter

from revobench.tabletop.verify_roller_sponge import (
    BARREL,
    BEVEL,
    BODIES,
    CENTERS,
    DAMPING,
    FOAM,
    GAP,
    GRIP,
    HALF_BARREL,
    HANDLE,
    HEIGHT,
    MASSES,
    MODELS,
    ORIGIN,
    PARK,
    PITCH,
    RADIUS,
    SCOUR,
    SKIN,
    SPAN,
    STIFFNESS,
    STRIPS,
    STROKE,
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


def sponge_finish(atlas):
    """Bake the two scan islands and their tangent normals side by side."""
    rng = np.random.default_rng(26)
    w, h = 1536, 1152

    def noise(sigma):
        field = gaussian_filter(rng.standard_normal((h, w), dtype="f"), sigma)
        return field / field.std()

    def tile(color, relief):
        dy, dx = np.gradient(relief)
        normal = np.stack((-dx, dy, np.ones_like(dx)), axis=-1)
        normal /= np.linalg.norm(normal, axis=2, keepdims=True)
        return np.hstack((color, 127.5 * (normal + 1))).clip(0, 255).astype("uint8")

    # Keep the colour and coarse cell structure from 026_sponge. Add small
    # cavities at several scales, shading the recesses and preserving the rims.
    with Image.open(atlas) as image:
        foam, pad = [
            np.asarray(image.crop((448, y, 2496, y + 1536)).convert("RGB").resize((w, h)), "f")
            for y in (320, 2304)
        ]
    grain = noise(0.6)
    cells = 0.72 * noise(2.5) + 0.52 * noise(1.15) + 0.2 * grain + 0.4 * noise(5)
    cells -= (foam[:, :, 2] - 115) / 105
    pores = np.clip((cells - 0.51) * 0.85, 0, 1)
    shade = 1.0 + 0.055 * grain - 0.32 * pores**1.5
    yellow = foam * [1.29, 1.02, 0.49] * shade[:, :, None]
    top = tile(yellow, 0.2 * grain - 1.45 * pores)

    # Fine, interlocking strands across the darker scouring face.
    strands = sum(np.exp(-0.5 * (noise(s) * s / 0.75) ** 2) for s in (3, 5, 9))
    fibres = strands + 0.28 * noise(0.6)
    green = pad * [0.17, 0.45, 0.4] * (0.74 + 0.46 * fibres[:, :, None])
    bottom = tile(green, 0.9 * fibres)
    Image.fromarray(np.vstack((top, bottom))).save(ROOT / "textures" / f"{TASK}_sponge.png")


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
    # Match the compliant assembly to the oriented extents of 026_sponge.
    t = sponge.bounding_box_oriented.primitive.transform
    p = (sponge.vertices - t[:3, 3]) @ t[:3, :3] * 1000
    p = p[:, [1, 2, 0]] * [1, -1, -1]
    np.testing.assert_allclose(np.ptp(p, axis=0), [WIDTH, SPAN, HEIGHT], atol=0.001)
    sponge_finish(atlas)
    return pin, v


def finish(stage, name, scan=None, prim=None):
    if prim is not None:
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
    texture = "sponge" if name == "scour" else name
    file = Sdf.AssetPath(f"../textures/{TASK}_{texture}.png")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    if texture == "sponge":
        uv = UsdShade.Shader.Define(stage, path + "/NormalUV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st1")
        bump = UsdShade.Shader.Define(stage, path + "/Normal")
        bump.CreateIdAttr("UsdUVTexture")
        bump.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(file)
        bump.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        bump.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        bump.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        bump.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.ConnectableAPI(), "result"
        )
        shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
            bump.ConnectableAPI(), "rgb"
        )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    if prim is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def rigid(prim, mass):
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


def pin_shapes(stage, path, mass):
    inertia = UsdPhysics.MassAPI(stage.GetPrimAtPath(path))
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


def pad_parts(index):
    """One thin scouring pad with a raised perimeter and interleaving foam edges.

    Each strip spans the width. Its sides overlap the lower rim in elevation
    only. Leave clearance down to the joint limit, even at the two end caps.
    All coordinates are in the part's rest frame, in mm.
    """
    width, length = WIDTH - 0.64, SPAN - 0.64
    if index is None:
        yield "cloth", (0, 0, 0.55), (WIDTH, SPAN, 1.1)
        for sign, name in ((-1, "left"), (1, "right")):
            yield name, (sign * (width / 2 - 0.7), 0, 5.0), (1.4, length, 7.8)
            yield name + "_rim", (0, sign * (length / 2 - 0.7), 5.0), (width - 2.8, 1.4, 7.8)
        return
    depth = PITCH - GAP
    yield "crown", (0, 0, HEIGHT - 0.75), (WIDTH, depth, 1.5)
    low = 8.8
    height = HEIGHT - 1.5 - low
    z = low + height / 2
    for sign, name in ((-1, "left"), (1, "right")):
        yield name, (sign * (WIDTH / 2 - 0.1), 0, z), (0.2, depth, height)
    if index in (0, len(STRIPS) - 1):
        sign = -1 if index == 0 else 1
        yield "end", (0, sign * (depth / 2 - 0.1), z), (WIDTH - 0.4, 0.2, height)


def pad_mesh(part, center, size):
    x, y, z = np.asarray(size) / 2
    if part == "crown":
        # Bevel the load-bearing edges of the contact hull.
        rings = [(x, y, -z), (x, y, z - BEVEL), (x - BEVEL, y - BEVEL, z)]
        points = [(i * a, j * b, h) for a, b, h in rings for i in (-1, 1) for j in (-1, 1)]
        solid = trimesh.convex.convex_hull(np.asarray(points))
    else:
        solid = trimesh.creation.box(extents=size)
    points = solid.vertices + center - [0, 0, HEIGHT / 2]
    return points, solid.faces


def pad_surface(stage):
    """A single welded shell, with a common edge loop at the material boundary."""
    half = np.array([WIDTH, SPAN, HEIGHT]) / 2
    radius = 1.3
    inner = half - radius
    # Four intervals per strip pitch. Include the exact centres as well as
    # the tangencies of the roundovers on all six faces.
    axes = [
        np.linspace(-inner[0], inner[0], 49),
        np.r_[-inner[1], np.linspace(*CENTERS[[0, -1]], 4 * (len(STRIPS) - 1) + 1), inner[1]],
        np.r_[-inner[2], -half[2] + 2.4, np.linspace(SCOUR - half[2], inner[2], 13)],
    ]
    rim = np.linspace(0, radius, 5)[:-1]
    axes = [np.r_[rim - h, a, h - rim[::-1]] for h, a in zip(half, axes, strict=True)]
    shape = tuple(map(len, axes))
    grid = np.arange(np.prod(shape)).reshape(shape)
    quads = []
    for axis in range(3):
        planes = grid.transpose(np.roll([0, 1, 2], -axis))
        for side in (0, -1):
            g = planes[side]
            face = np.stack((g[:-1, :-1], g[1:, :-1], g[1:, 1:], g[:-1, 1:]), axis=-1)
            face = face.reshape(-1, 4)
            quads.append(face[:, ::-1] if side == 0 else face)
    ids, faces = np.unique(np.concatenate(quads), return_inverse=True)
    faces = faces.reshape(-1, 4)
    indices = np.unravel_index(ids, grid.shape)
    points = np.column_stack([a[i] for a, i in zip(axes, indices, strict=True)])
    core = np.clip(points, -inner, inner)
    normals = points - core
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    points = core + radius * normals

    skin = UsdGeom.Mesh.Define(stage, SKIN)
    skin.CreateSubdivisionSchemeAttr("none")
    skin.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 4))
    skin.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
    skin.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((points / 1000).astype("f")))
    skin.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f")))
    skin.SetNormalsInterpolation("vertex")

    # Unfold each face of the scan outwards around all four edges. Adjacent
    # walls share UVs even across the rounded corners. Only the two different
    # materials have an atlas boundary. UVs stay fixed throughout compression.
    x, y, z = points[faces].transpose(2, 0, 1)
    lower = z.mean(axis=1, keepdims=True) < SCOUR - half[2]
    fold = np.where(lower, half[2] + z, half[2] - z)
    u = 0.25 + (y + fold * (y / half[1]) ** 3) / 292
    v = np.where(lower, 0.25, 0.75) - (x + fold * (x / half[0]) ** 3) / 219
    uv = np.column_stack((u.ravel(), v.ravel())).astype("f")
    for channel in ("st", "st1"):
        UsdGeom.PrimvarsAPI(skin).CreatePrimvar(
            channel, Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        ).Set(Vt.Vec2fArray.FromNumpy(uv))
        uv[:, 0] += 0.5
    binding = UsdShade.MaterialBindingAPI.Apply(skin.GetPrim())
    binding.Bind(UsdShade.Material.Get(stage, "/World/Looks/sponge"))
    scour = binding.CreateMaterialBindSubset("backing", np.flatnonzero(lower).tolist())
    UsdShade.MaterialBindingAPI.Apply(scour.GetPrim()).Bind(
        UsdShade.Material.Get(stage, "/World/Looks/scour")
    )


def foam_link(stage, path, index, offset, mass):
    prim = stage.GetPrimAtPath(path)
    rigid(prim, mass)
    if index is None:
        UsdPhysics.ArticulationRootAPI.Apply(prim)
        physx(prim, "Articulation", "sleepThreshold", 0.0)
    else:
        joint = UsdPhysics.PrismaticJoint.Define(stage, "/Springs/" + STRIPS[index])
        joint.CreateBody0Rel().SetTargets(["/Objects/sponge"])
        joint.CreateBody1Rel().SetTargets([path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0, offset / 1000, 0))
        joint.CreateAxisAttr("Z")
        joint.CreateLowerLimitAttr(-STROKE / 1000)
        joint.CreateUpperLimitAttr(0)
        spring = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
        spring.CreateTypeAttr("force")
        spring.CreateStiffnessAttr(STIFFNESS)
        spring.CreateDampingAttr(DAMPING)
        spring.CreateTargetPositionAttr(0)
        spring.CreateTargetVelocityAttr(0)

    for part, center, size in pad_parts(index):
        points, faces = pad_mesh(part, center, size)
        if part != "crown":
            box = UsdGeom.Cube.Define(stage, path + "/" + part)
            box.CreateSizeAttr(1)
            box.AddTranslateOp().Set(Gf.Vec3d(*points.mean(0)) * 0.001)
            box.AddScaleOp().Set(Gf.Vec3f(*size) * 0.001)
            shape = box.GetPrim()
        else:
            shape = mesh(stage, path + "/" + part, points, faces)
            UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
        bind(shape, UsdShade.Material.Get(stage, "/Foam"))


def build(physical, pin=None):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        physics_material(stage, "/Foam", *FOAM[:2])
        UsdGeom.Scope.Define(stage, "/Springs")
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        finish(stage, "sponge")
        finish(stage, "scour")
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, name in enumerate(BODIES):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        y, z = (PARK, RADIUS) if i == 0 else (0 if i == 1 else CENTERS[i - 2], HEIGHT / 2)
        xyz = Gf.Vec3d(*(ORIGIN + np.array([0, y, z + 0.1]) * 0.001))
        if physical:
            obj.AddTranslateOp().Set(xyz)
            obj.AddOrientOp().Set(Gf.Quatf(1))
        else:
            obj.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(xyz))
        if i:
            if physical:
                foam_link(stage, path, None if i == 1 else i - 2, y, MASSES[i])
            elif i == 1:
                pad_surface(stage)
            # Keep the measured strip frames for pose inspection, without geometry.
        elif physical:
            rigid(obj.GetPrim(), MASSES[i])
            pin_shapes(stage, path, MASSES[i])
        else:
            scan, points = pin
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
