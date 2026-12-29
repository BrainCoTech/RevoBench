"""Build the concert harp with PYTHONPATH=src and usd-core."""

import numpy as np
from build_common import MODELS, layer, physx
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from revobench.tabletop.concert_harp_model import (
    BOTTOM,
    CENTRES,
    COUNT,
    FRACTION,
    LENGTHS,
    RADIUS,
    STRINGS,
    TASK,
    TOP,
    Y,
    neck,
    soundboard,
)


def collider(prim, material):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def material(stage, path, static, dynamic):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(0)
    return mat


def string(stage, i, gut=None):
    """Pin each half at its outer end. A D6 seam transfers transverse loads.

    The seam is free axially for the second-order shortening as the two
    segments incline. Their round tips overlap at the vibration antinode.
    """
    physical = gut is not None
    root = "/Objects/" if physical else "/World/Objects/"
    paths = [root + name for name in STRINGS[2 * i : 2 * i + 2]]
    color = {0: (0.76, 0.012, 0.025), 3: (0.012, 0.105, 0.64)}.get(
        i % 7, (0.84, 0.69, 0.43) if i < 8 else (0.94, 0.89, 0.74)
    )
    k = 118 - 36 * FRACTION[i]
    damping = 0.074 - 0.021 * FRACTION[i]
    for j, path in enumerate(paths):
        length = float(LENGTHS[i, j])
        p = Gf.Vec3d(0, Y[i], CENTRES[i, j])
        obj = UsdGeom.Xform.Define(stage, path)
        capsule = UsdGeom.Capsule.Define(stage, path + "/Gut")
        capsule.CreateAxisAttr("Z")
        capsule.CreateHeightAttr(length)
        capsule.CreateRadiusAttr(float(RADIUS[i]))
        if not physical:
            obj.AddTransformOp().Set(Gf.Matrix4d().SetTranslate(p))
            capsule.CreateDisplayColorAttr([color])
            continue
        obj.AddTranslateOp().Set(p)
        obj.AddOrientOp().Set(Gf.Quatf(1))
        prim = obj.GetPrim()
        body = UsdPhysics.RigidBodyAPI.Apply(prim)
        body.CreateRigidBodyEnabledAttr(True)
        body.CreateKinematicEnabledAttr(False)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(float(0.0035 + 0.0025 * FRACTION[i]))
        prim.CreateAttribute("physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False).Set(
            False
        )
        physx(prim, "RigidBody", "sleepThreshold", 0.0)
        physx(prim, "ContactReport", "threshold", 0.0)
        collider(capsule.GetPrim(), gut)
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/Suspension/" + STRINGS[i * 2 + j])
        joint.CreateAxisAttr("Y")
        joint.CreateBody1Rel().SetTargets([path])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0, float(Y[i]), float((BOTTOM, TOP)[j][i])))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, (j - 0.5) * length))
        # Convert point spring N/m to torque per degree, shared by both hinges.
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(0)
        drive.CreateTargetVelocityAttr(0)
        drive.CreateStiffnessAttr(float(np.deg2rad(k * length**2 / 2)))
        drive.CreateDampingAttr(float(np.deg2rad(damping * length**2 / 2)))
    if physical:
        seam = UsdPhysics.Joint.Define(stage, f"/Suspension/bridge_{i:02}")
        seam.CreateBody0Rel().SetTargets(paths[:1])
        seam.CreateBody1Rel().SetTargets(paths[1:])
        seam.CreateLocalPos0Attr(Gf.Vec3f(0, 0, float(LENGTHS[i, 0] / 2)))
        seam.CreateLocalPos1Attr(Gf.Vec3f(0, 0, -float(LENGTHS[i, 1] / 2)))
        seam.CreateCollisionEnabledAttr(False)
        limit = UsdPhysics.LimitAPI.Apply(seam.GetPrim(), "transX")
        limit.CreateLowAttr(1)
        limit.CreateHighAttr(-1)


def frame():
    """Closed swept sections in world coordinates, shared by RTX and PhysX."""
    import trimesh

    parts = {key: [] for key in ("Walnut", "Maple", "Gold", "Ebony", "Brass")}

    def tube(material, centres, width, depth, *, n=24, exponent=1.0, flutes=0):
        centres = np.asarray(centres)
        tangent = np.gradient(centres, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        seed = [1, 0, 0] if abs(tangent[0, 0]) < 0.9 else [0, 1, 0]
        v = np.cross(tangent, seed)
        v /= np.linalg.norm(v, axis=1)[:, None]
        u = np.cross(v, tangent)
        angles = 2 * np.pi * np.arange(n) / n
        profile = 1 + 0.056 * np.cos(flutes * angles) if flutes else 1.0
        a, b = np.cos(angles), np.sin(angles)
        x, y = (np.sign(c) * np.abs(c) ** exponent * profile for c in (a, b))
        xyz = (
            centres[:, None, :]
            + (u.T * width).T[:, None, :] * x[None, :, None]
            + (v.T * depth).T[:, None, :] * y[None, :, None]
        )
        faces = []
        for j in range(len(centres) - 1):
            for k in range(n):
                p, q = j * n + k, j * n + (k + 1) % n
                faces.extend(((p, q, q + n), (p, q + n, p + n)))
        offset = (len(centres) - 1) * n
        for k in range(1, n - 1):
            faces.extend(((0, k + 1, k), (offset, offset + k, offset + k + 1)))
        parts[material].append(trimesh.Trimesh(xyz.reshape(-1, 3), faces, process=False))

    def rod(material, a, b, radius, **opts):
        tube(material, [a, b], radius, radius, **opts)

    # The bell-shaped resonator sits behind the spruce-coloured face.
    y = np.linspace(0.245, 0.855, 48)
    z = soundboard(y)
    t = np.linspace(0, 1, len(y))
    width = 0.034 + 0.090 * t**1.5
    depth = 0.038 + 0.040 * t

    def beam(mat, x, offset, w, d, exponent):
        points = np.stack([x + 0 * y, y - 0.871 * offset, z - 0.492 * offset], axis=1)
        tube(mat, points, w, d, exponent=exponent)

    beam("Walnut", 0, depth + 0.012, width, depth, 0.74)
    beam("Maple", 0, 0.008, width, 0.008, 0.28)
    beam("Walnut", 0, 0, 0.010, 0.003, 0.48)
    for sign in (-1, 1):
        for f in (0.87, 0.94):
            beam("Gold", sign * f * width, 0.0009, 0.00135, 0.0018, 0.8)
        # A pinstripe on each cheek.
        beam("Brass", sign * width, 0.027 + 0.019 * t, 0.002, 0.003, 0.7)
    # Harmonic neck, gold edging and two rows of brass hardware.
    y = np.linspace(0.229, 0.905, 96)
    z = neck(y)

    def curve(mat, x, dz, w, d, power):
        tube(mat, np.stack([x + y * 0, y, z + dz], axis=1), w, d, exponent=power)

    curve("Walnut", 0, 0.043, 0.037, 0.055, 0.49)
    curve("Maple", 0, 0.095, 0.033, 0.006, 0.5)
    for sign in (-1, 1):
        for dz in (0.012, 0.081):
            curve("Gold", sign * 0.036, dz, 0.0022, 0.0022, 1)
        curve("Brass", sign * 0.037, 0.046, 0.0018, 0.026, 0.4)
    tube(
        "Walnut",
        [
            (0, 0.249, 1.186),
            (0, 0.224, 1.261),
            (0, 0.218, 1.40),
            (0, 0.235, 1.507),
            (0, 0.256, 1.519),
        ],
        [0.036, 0.042, 0.041, 0.037, 0.024],
        [0.035, 0.042, 0.04, 0.034, 0.023],
        exponent=0.62,
    )
    for yy, lo, hi in zip(Y, BOTTOM, TOP, strict=True):
        rod("Gold", (0, yy, lo - 0.006), (0, yy, lo + 0.005), 0.0045, n=14)
        rod("Ebony", (0, yy, hi - 0.009), (0, yy, hi + 0.021), 0.003, n=12)
        for dz, rx, r in ((0.026, 0.050, 0.0042), (0.061, 0.045, 0.0038)):
            rod("Gold", (-rx, yy, hi + dz), (rx, yy, hi + dz), r, n=12)
            for sign in (-1, 1):
                rod("Brass", (sign * 0.037, yy, hi + dz), (sign * 0.042, yy, hi + dz), 0.006, n=12)
        rod("Ebony", (-0.057, yy, hi + 0.026), (-0.050, yy, hi + 0.026), 0.0037, n=6)

    # Fluted column, turned capitals and stepped gilded crown.
    def shaft(mat, levels, radii, flutes=0):
        tube(
            mat,
            [(0, 0.875 + 0.010 * h, h) for h in levels],
            radii,
            radii,
            n=96 if flutes else 40,
            flutes=flutes,
        )

    shaft(
        "Walnut",
        [0.092, 0.175, 0.231, 0.31, 0.50, 1.48, 1.632, 1.725, 1.84],
        [0.076, 0.065, 0.054, 0.043, 0.039, 0.037, 0.042, 0.059, 0.054],
        16,
    )
    for h, r in (
        (0.17, 0.069),
        (0.223, 0.060),
        (0.292, 0.051),
        (1.635, 0.048),
        (1.683, 0.056),
        (1.719, 0.064),
        (1.855, 0.071),
    ):
        shaft(
            "Gold",
            [h - 0.014, h - 0.009, h - 0.003, h + 0.006, h + 0.014],
            [r * 0.85, r, r * 0.95, r, r * 0.84],
        )
    shaft("Walnut", [1.85, 1.88, 1.916, 1.936, 1.946], [0.065, 0.076, 0.062, 0.042, 0.019])
    shaft("Brass", [1.93, 1.941, 1.952, 1.965, 1.981], [0.046, 0.035, 0.027, 0.022, 0.003])
    for j in range(16):
        a = j * np.pi / 8
        zs = np.linspace(1.68, 1.84, 20)
        radius = 0.05 + 0.013 * np.sin((zs - 1.68) * 16)
        tube(
            "Gold",
            np.stack([radius * np.cos(a), 0.875 + 0.010 * zs + radius * np.sin(a), zs], axis=1),
            0.003,
            0.003,
            n=10,
        )
    for mat, z0, z1, x, w in (
        ("Ebony", 0, 0.023, 0.184, 0.223),
        ("Walnut", 0.020, 0.119, 0.18, 0.219),
        ("Gold", 0.044, 0.051, 0.182, 0.221),
        ("Gold", 0.101, 0.111, 0.183, 0.221),
        ("Walnut", 0.114, 0.15, 0.161, 0.20),
    ):
        tube(mat, [(0, 0.775, z0), (0, 0.775, z1)], x, w, n=44, exponent=0.62)
    for j in range(-3, 4):
        x = j * 0.042
        rod("Brass", (x, 0.629, 0.086), (1.13 * x, 0.546, 0.049), 0.007, n=12)
        tube(
            "Gold", [(1.13 * x, 0.55, 0.05), (1.17 * x, 0.508, 0.053)], 0.014, 0.006, exponent=0.48
        )
    return {name: trimesh.util.concatenate(items) for name, items in parts.items()}


def wood_texture():
    from PIL import Image
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(27)
    v, u = np.mgrid[:1024, :512]
    noise = rng.normal(size=u.shape)
    grain = u + 5 * np.sin(0.013 * v + 0.01 * u) + 92 * gaussian_filter(noise, (32, 6), mode="wrap")
    curl = 6 * np.sin(0.063 * v + 0.013 * grain + np.sin(0.021 * grain))
    tone = (
        curl
        + 9 * np.sin(0.53 * grain)
        + 6 * np.sin(0.177 * grain)
        + 3 * np.sin(2.9 * grain)
        + 39 * gaussian_filter(noise, (7, 0.52), mode="wrap")
        + 3 * noise
    )
    for name, base in (("Walnut", [139, 73, 39]), ("Maple", [222, 171, 105])):
        rgb = base + tone[:, :, None] * [1.0, 0.77, 0.48]
        Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).save(
            MODELS.parent / "textures" / f"{TASK}_{name}.png"
        )


def finish(stage, prim, name, xyz):
    from pxr import Vt

    mat = UsdShade.Material.Define(stage, "/World/Looks/" + name)
    surf = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Finish"))
    surf.CreateIdAttr("UsdPreviewSurface")
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.30)
    color = surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if name in ("Walnut", "Maple"):
        uv = np.stack(
            [
                0.51 + xyz[:, 0] * 1.78 + (xyz[:, 1] - 0.74) * 0.33,
                0.03 + xyz[:, 2] * 0.45 + xyz[:, 1] * 0.05,
            ],
            axis=1,
        )
        UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        ).Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))
        reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("UV"))
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Grain"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(f"../textures/{TASK}_{name}.png")
        )
        for axis in ("S", "T"):
            tex.CreateInput("wrap" + axis, Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        color.ConnectToSource(tex.ConnectableAPI(), "rgb")
    else:
        color.Set(
            {
                "Brass": (0.57, 0.264, 0.064),
                "Gold": (0.91, 0.535, 0.145),
                "Ebony": (0.018, 0.013, 0.01),
            }[name]
        )
        surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.82 if name != "Ebony" else 0.1)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def build(parts, physical):
    from pxr import Vt

    stage = layer()
    root = "" if physical else "/World"
    if physical:
        gut = material(stage, "/StringMaterial", 0.38, 0.28)
        frame_mat = material(stage, "/FrameMaterial", 0.55, 0.40)
        # The pedestal STL extends 1.62e-16 m below zero. Round the
        # supporting plane down one double precision unit at metre scale.
        floor = UsdGeom.Mesh.Define(stage, "/Floor")
        z = -float(np.finfo(float).eps)
        floor.CreatePointsAttr([(-75, -75, z), (75, -75, z), (75, 75, z), (-75, 75, z)])
        floor.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
        floor.CreateFaceVertexCountsAttr([3, 3])
        floor.CreateSubdivisionSchemeAttr("none")
        collider(floor.GetPrim(), frame_mat)
    else:
        gut = None
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.Xform.Define(stage, root + "/Objects")
    for i in range(COUNT):
        string(stage, i, gut)
    for name, mesh in parts.items():
        obj = UsdGeom.Mesh.Define(stage, root + "/Frame/" + name)
        obj.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(mesh.vertices.astype("f")))
        obj.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.faces.ravel().astype("i")))
        obj.CreateFaceVertexCountsAttr(Vt.IntArray(len(mesh.faces), 3))
        obj.CreateSubdivisionSchemeAttr("none")
        if physical:
            collider(obj.GetPrim(), frame_mat)
            UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr("none")
            # Strings terminate inside pins and ferrules. Only the internal
            # frame/string pairs are excluded, never a robot collider.
            UsdPhysics.FilteredPairsAPI.Apply(obj.GetPrim()).CreateFilteredPairsRel().SetTargets(
                ["/Objects/" + key for key in STRINGS]
            )
        else:
            finish(stage, obj.GetPrim(), name, mesh.vertices)
    stage.GetRootLayer().Export(str(MODELS / (TASK + ("_physics" if physical else "") + ".usdc")))


def scene():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.OverridePrim("/World/Table").SetActive(False)
    views = [
        ("Overview", (2.79, 2.22, 1.54), (0, 0.365, 0.99), 20.5),
        ("Detail", (-1.17, 1.31, 1.38), (0, 0.583, 1.153), 27),
        ("Profile", (-2.67, 0.352, 1.118), (0, 0.334, 0.984), 18.5),
        ("LeftPluck", (0.267, 1.064, 1.155), (-0.038, 0.685, 1.071), 25),
        ("RightPluck", (-0.233, 0.797, 1.32), (0.045, 0.45, 1.205), 24),
    ]
    for name, eye, look, lens in views:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(lens)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {"position": Gf.Vec3d(*views[0][1]), "target": Gf.Vec3d(*views[0][2])},
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(root)
    out.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference("../models/studio.usdc"),
        Sdf.Reference(f"../models/{TASK}.usdc"),
    ]
    (MODELS.parent / "scenes" / f"{TASK}.usda").write_text(
        out.ExportToString().rstrip() + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    wood_texture()
    parts = frame()
    build(parts, True)
    build(parts, False)
    scene()
