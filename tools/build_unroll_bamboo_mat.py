"""Build the split bamboo, passive hinge chain and Public scene in metres."""

from math import asin, cos, pi, sin, sqrt

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.ndimage import gaussian_filter, map_coordinates

from revobench.tabletop.verify_unroll_bamboo_mat import (
    BAMBOO,
    BODIES,
    DAMPING,
    FLAT,
    GAP,
    LEAD,
    LIMIT,
    MASS,
    MODELS,
    ORIGIN,
    PIN,
    PITCH,
    RADIUS,
    SPAN,
    STIFFNESS,
    TASK,
    THICK,
)


def layer():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    return stage


def physx(prim, api, key, value, dtype=Sdf.ValueTypeNames.Float):
    prim.AddAppliedSchema("Physx" + api + "API")
    prim.CreateAttribute("physx" + api + ":" + key, dtype, False).Set(value)


def coil():
    """Integrate equal chords along the inward spiral of the lashing."""
    y, z = -PITCH / 2, THICK / 2 + PIN + 0.06
    angle = 0.0
    for i in range(len(BODIES)):
        if i >= FLAT:
            r = sqrt(RADIUS**2 - LEAD / pi * PITCH * (i - FLAT + 0.5))
            angle += 2 * asin(PITCH / (2 * r))
        dy, dz = cos(angle) * PITCH, sin(angle) * PITCH
        mid = [0, y + dy / 2 + PIN * sin(angle), z + dz / 2 - PIN * cos(angle)]
        yield ORIGIN + np.array(mid) / 1000, angle
        y, z = y + dy, z + dz


def geometry():
    """A single convex strip with rounded arrises and bevelled end grain."""
    u, v = (PITCH - GAP) / 2, THICK / 2
    a = np.concatenate([np.linspace(i, i + 1, 4) for i in range(4)]) * (pi / 2)
    n = np.column_stack([np.cos(a), np.sin(a)])
    corners = np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], 4, axis=0)
    radius = 0.85
    rings = []
    for x, b in [(-SPAN / 2, 0.45), (-SPAN / 2 + 0.45, 0), (SPAN / 2 - 0.45, 0), (SPAN / 2, 0.45)]:
        profile = corners * [u - radius, v - radius] + (radius - b) * n
        rings.extend(np.column_stack([np.full(len(a), x), profile]))
    faces = []
    size = len(a)
    for ring in range(3):
        for i in range(size):
            p = ring * size + i
            q = ring * size + (i + 1) % size
            faces.extend([(p, q, q + size), (p, q + size, p + size)])
    end = 3 * size
    for i in range(1, size - 1):
        faces.extend([(0, i + 1, i), (end, end + i, end + i + 1)])
    return np.asarray(rings), np.asarray(faces)


def strip(stage, path):
    points, faces = geometry()
    obj = UsdGeom.Mesh.Define(stage, path)
    obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((points * 0.001).astype("f")))
    obj.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
    obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
    obj.CreateSubdivisionSchemeAttr("none")
    return obj.GetPrim()


def body(stage, path, mat, root):
    prim = stage.GetPrimAtPath(path)
    rigid = UsdPhysics.RigidBodyAPI.Apply(prim)
    rigid.CreateRigidBodyEnabledAttr(True)
    rigid.CreateKinematicEnabledAttr(False)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(MASS)
    physx(prim, "RigidBody", "disableGravity", False, Sdf.ValueTypeNames.Bool)
    physx(prim, "RigidBody", "sleepThreshold", 0.0)
    physx(prim, "ContactReport", "threshold", 0.0)
    if root:
        UsdPhysics.ArticulationRootAPI.Apply(prim)
        physx(prim, "Articulation", "enabledSelfCollisions", True, Sdf.ValueTypeNames.Bool)
        physx(prim, "Articulation", "sleepThreshold", 0.0)
        physx(prim, "Articulation", "solverPositionIterationCount", 32, Sdf.ValueTypeNames.Int)
        physx(prim, "Articulation", "solverVelocityIterationCount", 4, Sdf.ValueTypeNames.Int)
    shape = strip(stage, path + "/bamboo")
    UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
    physx(shape, "Collision", "contactOffset", 0.00025)
    physx(shape, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(shape).Bind(mat, materialPurpose="physics")


def hinge(stage, i, initial):
    joint = UsdPhysics.RevoluteJoint.Define(stage, f"/Cotton/binding_{i:02d}")
    joint.CreateBody0Rel().SetTargets(["/Objects/" + BODIES[i - 1]])
    joint.CreateBody1Rel().SetTargets(["/Objects/" + BODIES[i]])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, PITCH / 2000, PIN / 1000))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, -PITCH / 2000, PIN / 1000))
    joint.CreateAxisAttr("X")
    joint.CreateLowerLimitAttr(-2.0)
    joint.CreateUpperLimitAttr(LIMIT)
    prim = joint.GetPrim()
    prim.AddAppliedSchema("PhysicsJointStateAPI:angular")
    prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float, False).Set(
        initial * 180 / pi
    )
    # A passive torsion spring. USD specifies the coefficient per degree.
    # The rest angle and zero velocity stay constant throughout the run.
    drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(STIFFNESS * pi / 180)
    drive.CreateDampingAttr(DAMPING * pi / 180)
    drive.CreateTargetPositionAttr(0.0)
    drive.CreateTargetVelocityAttr(0.0)


def physical():
    stage = layer()
    table = stage.DefinePrim("/Table")
    table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    mat = UsdShade.Material.Define(stage, "/Bamboo")
    material = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    material.CreateStaticFrictionAttr(BAMBOO[0])
    material.CreateDynamicFrictionAttr(BAMBOO[1])
    material.CreateRestitutionAttr(0.0)
    UsdGeom.Xform.Define(stage, "/Objects")
    UsdGeom.Scope.Define(stage, "/Cotton")
    previous = 0.0
    for i, (xyz, a) in enumerate(coil()):
        path = "/Objects/" + BODIES[i]
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp().Set(Gf.Vec3d(*xyz))
        obj.AddOrientOp().Set(Gf.Quatf(cos(a / 2), sin(a / 2), 0, 0))
        body(stage, path, mat, i == 0)
        if i:
            hinge(stage, i, a - previous)
        previous = a
    return stage


def save_physics():
    out = Sdf.Layer.CreateAnonymous()
    stage = physical()
    out.TransferContent(stage.GetRootLayer())
    out.GetPrimAtPath("/Table").referenceList.explicitItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    out.Export(str(MODELS / f"{TASK}_physics.usdc"))


# Each rectified strip has its own grain and two end-grain islands. The two
# stitches at each station pass over the actual radiused edges of the strip.
W, TILE, PAD = 2048, 192, 6
AREA = SPAN + 28
CORDS = (-138, -84, -28, 28, 84, 138)


def perimeter():
    points, _ = geometry()
    ring = points[16:32, 1:]
    lengths = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
    return np.r_[0.0, np.cumsum(lengths)]


def wrap(index, prim):
    points, faces = geometry()
    s = perimeter()
    # Use a face-varying seam. Neither drawing nor tactile sensing needs a
    # duplicate vertex, a separate sleeve or an approximation of the profile.
    along = faces % 16
    seam = np.ptp(along, axis=1) == 15
    along[seam] = np.where(along[seam] == 0, 16, along[seam])
    x, y, z = points[faces].transpose(2, 0, 1)
    cap = np.all(np.abs(x) == SPAN / 2, axis=1)
    u = x / AREA + 0.5
    v = PAD + (TILE - PAD * 2) * s[along] / s[-1]
    u[cap] = (np.sign(x[cap]) * (SPAN / 2 + 7) + y[cap]) / AREA + 0.5
    v[cap] = TILE / 2 - z[cap] * W / AREA
    uv = np.column_stack([u.ravel(), 1 - (index * TILE + v.ravel()) / (TILE * len(BODIES))])
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))
    # Smooth the long curves but retain the two planes of each sawn end.
    phi = np.linspace(0, pi / 2, 4) + np.arange(4)[:, None] * pi / 2
    dirs = np.column_stack((np.cos(phi.ravel()), np.sin(phi.ravel())))
    normals = np.column_stack((np.zeros(x.size), dirs[faces.ravel() % 16]))
    normals = normals.reshape(*x.shape, 3)
    bevel = (~cap) & (np.ptp(x, axis=1) < 1)
    normals[bevel, :, 0] = np.sign(x[bevel])
    normals[cap] = np.sign(x[cap])[:, :, None] * [1, 0, 0]
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    obj = UsdGeom.Mesh(prim)
    obj.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype("f")))
    obj.SetNormalsInterpolation("faceVarying")


def texture(index):
    """Long vascular bundles, occasional nodes, sawn pores and cotton twill."""
    rng = np.random.default_rng(53100 + index)
    rows, cols = np.indices((TILE, W), dtype=np.float32) + 0.5
    s = (rows - PAD) * perimeter()[-1] / (TILE - PAD * 2)
    x = (cols / W - 0.5) * AREA
    split = rng.uniform(-0.07, 0.05)
    # Correlate fine fibres along the stalk. Long, gently wandering bands
    # interrupt the otherwise parallel split lines at the culm nodes.
    warp = rows + 0.8 * np.sin(x / 29 + s / 4) + 0.19 * np.sin(x / 7 + index)
    node = x - rng.uniform(-116, 116) + 0.42 * np.cos(s * 1.3) + s * rng.uniform(-0.2, 0.2)
    if index % 3:
        node += 350
    warp += np.sin(s * 2) * np.exp(-abs(node) / 4) * 1.8

    def grain(width, length):
        raw = rng.standard_normal((TILE, W), dtype=np.float32)
        bands = gaussian_filter(raw, (width, length))
        return map_coordinates(bands / bands.std(), [warp, cols], order=1, mode="reflect")

    sparse = np.clip(grain(0.6, 60) - 0.8, 0, 2.5)
    lum = 1.0 + split + 0.035 * grain(8, 83) + 0.024 * grain(1.4, 14)
    lum -= 0.063 * sparse + 0.13 * np.exp(-abs(node) / 1.7)
    lum += 0.052 * np.exp(-abs(node - 1.3) / 0.55) + 0.02 * grain(0.25, 2)
    lum -= 0.07 * np.exp(-abs(abs(x) - SPAN / 2) / 1.6)
    tint = np.array([213, 171 + split * 100, 99 + split * 165], dtype=np.float32)
    rgb = tint * lum[..., None]
    rough = rng.normal(0, 0.018, s.shape).astype("f")
    pores = np.clip(gaussian_filter(rough, 0.8) * 130 - 0.6, 0, 2)
    end = abs(x) > SPAN / 2 + 0.7
    rgb[end] = (0.88 - 0.16 * pores[end, None]) * tint
    rgb += 150 * rough[..., None]

    # Each doubled lashing crosses at the thin edge. The darker strand
    # disappears below the ivory one, alternating over and under each split.
    for station, center in enumerate(CORDS):
        mask = np.abs(x - center) < 3.2
        along = s[mask]
        phase = 2 * pi * along / perimeter()[-1]
        drift = 0.09 * np.sin(phase * 3 + station + index) + 0.055 * np.cos(phase * 8)
        offset = np.tanh(2.7 * np.sin(phase + 0.25)) * (-1) ** index
        for sign, yarn in [(-1, [99, 65, 39]), (1, [246, 224, 179])]:
            u = x[mask] - center - drift - sign * 0.8 * offset
            twist = 2 * pi * (u * 1.7 + along * 1.55) + 0.3 * np.sin(phase * 5)
            r = abs(u) / (0.685 + 0.04 * np.cos(twist))
            fibres = np.cos(twist) + 0.32 * np.sin(2 * twist)
            light = 0.58 + 0.42 * np.sqrt(np.maximum(0, 1 - r**2))
            light += 0.105 * fibres + rough[mask] * 2.2
            shadow = (1 - 0.34 * np.exp(-np.maximum(0, r - 1) * 2))[:, None]
            alpha = np.clip((1.12 - r) * 4.2, 0, 1)[:, None]
            rgb[mask] = rgb[mask] * shadow * (1 - alpha) + alpha * light[:, None] * yarn
    return np.clip(rgb, 0, 255).astype(np.uint8)


def finish(stage):
    atlas = f"{TASK}_bamboo.png"
    image = np.vstack([texture(i) for i in range(len(BODIES))])
    Image.fromarray(image).save(MODELS.parent / "textures" / atlas)
    path = "/World/Looks/WovenBamboo"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Finish")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    uv = UsdShade.Shader.Define(stage, path + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Atlas")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../textures/" + atlas))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def display():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    mat = finish(stage)
    UsdGeom.Xform.Define(stage, "/World/Objects")
    for i, (xyz, a) in enumerate(coil()):
        path = "/World/Objects/" + BODIES[i]
        obj = UsdGeom.Xform.Define(stage, path)
        transform = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), a * 180 / pi))
        obj.AddTransformOp().Set(transform.SetTranslateOnly(Gf.Vec3d(*xyz)))
        prim = strip(stage, path + "/bamboo")
        wrap(i, prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)
    stage.GetRootLayer().Export(str(MODELS / f"{TASK}.usdc"))


def scene():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    views = [
        ("Overview", [0.81, 1.84, 1.925], [0, 0.305, 1.112], 22),
        ("Detail", [0.48, 1.34, 1.41], [0, 0.464, 0.945], 26),
        ("Profile", [1.33, 0.614, 1.114], [0, 0.26, 1.031], 27),
        ("Push1", [0.343, 0.97, 1.154], [0, 0.389, 0.896], 32),
        ("MidHold", [-0.676, 0.719, 1.11], [0, 0.466, 0.89], 31),
        ("Push2", [0.40, 1.141, 1.17], [0, 0.582, 0.894], 32),
        ("Final", [0.245, 1.015, 1.715], [0, 0.598, 0.83], 26),
    ]
    for name, eye, target, lens in views:
        camera = UsdGeom.Camera.Define(stage, "/World/" + name)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        camera.CreateFocalLengthAttr(lens)
        camera.CreateHorizontalApertureAttr(24)
        camera.CreateVerticalApertureAttr(15)
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(view.GetInverse())
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {"position": Gf.Vec3d(*views[1][1]), "target": Gf.Vec3d(*views[1][2])},
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference(f"../models/{TASK}.usdc"),
    ]
    path = MODELS.parent / "scenes" / f"{TASK}.usda"
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    save_physics()
    display()
    scene()
