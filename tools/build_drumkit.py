"""Build the acoustic quartet and the matching TGS colliders (dimensions in mm)."""

import sys
from itertools import pairwise

import numpy as np
from build_common import MODELS, layer, physx
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(MODELS.parent.parent))
from revobench.tabletop.drumkit_motion import (
    DIGITS,
    KIT,
    OPEN,
    PIECES,
    SIDES,
    START,
    STICKS,
    stick_start,
)

# Linear RGB, metalness, roughness. The four textured finishes occupy atlas rows.
FINISH = {
    "maple": ((0.36, 0.045, 0.015), 0.12, 0.25),
    "hickory": ((0.77, 0.48, 0.19), 0.02, 0.45),
    "bronze": ((0.68, 0.39, 0.10), 0.84, 0.32),
    "coating": ((0.83, 0.81, 0.77), 0.02, 0.77),
    "chrome": ((0.68, 0.71, 0.76), 0.90, 0.21),
    "steel": ((0.28, 0.32, 0.35), 0.78, 0.32),
    "felt": ((0.022, 0.018, 0.016), 0, 0.91),
    "brass": ((0.72, 0.39, 0.085), 0.77, 0.25),
    "ink": ((0.021, 0.025, 0.029), 0.24, 0.39),
}
T = Sdf.ValueTypeNames


def artwork():
    rng = np.random.default_rng(167)
    y, x = np.mgrid[0:512, 0:1024] / 512
    noise = rng.normal(size=x.shape)
    grain = y + 0.008 * np.sin(17 * x + 11 * y) + 0.012 * np.sin(5 * x - 23 * y)
    curl = (
        0.10 * np.sin(80 * grain)
        + 0.08 * np.sin(510 * grain)
        + 0.037 * np.cos(1620 * grain)
    )
    maple = (1 + curl + 0.027 * noise + 0.044 * np.sin(51 * x + 5 * np.sin(8 * y))) * (
        0.54 + 0.46 * np.sin(np.pi * y) ** 0.6
    )
    hickory = 1 + 0.4 * curl + 0.027 * noise
    r = np.hypot(x - 1, 2 * y - 1)
    bronze = 1 + 0.069 * np.cos(990 * r) + 0.04 * np.cos(311 * r) + 0.03 * noise
    bronze -= 0.12 * ((r > 0.32) & (r < 0.34) | (r > 0.94) & (r < 0.955))
    skin = 0.99 + 0.037 * noise - 0.09 * np.exp(-r * r * 8)
    bands = []
    for shade, color in zip(
        (maple, hickory, bronze, skin),
        [(169, 62, 30), (227, 182, 125), (227, 143, 67), (235, 231, 219)],
        strict=True,
    ):
        bands.append(shade[..., None] * color)
    Image.fromarray(np.clip(np.vstack(bands), 0, 255).astype("uint8")).save(
        MODELS.parent / "textures/drumkit.png"
    )


def materials(stage, physics):
    if physics:
        for name, sf, df, bounce in [
            ("Grip", 0.95, 0.85, 0),
            ("Wood", 0.25, 0.20, 0.40),
            ("Kit", 0.32, 0.25, 0.09),
        ]:
            mat = UsdShade.Material.Define(stage, "/" + name)
            api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            api.CreateStaticFrictionAttr(sf)
            api.CreateDynamicFrictionAttr(df)
            api.CreateRestitutionAttr(bounce)
        return
    for i, (name, (color, metal, rough)) in enumerate(FINISH.items()):
        path = "/World/Looks/Kit_" + name
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", T.Float).Set(rough)
        shader.CreateInput("metallic", T.Float).Set(metal)
        diffuse = shader.CreateInput("diffuseColor", T.Color3f)
        diffuse.Set(Gf.Vec3f(*color))
        if i < 4:
            reader = UsdShade.Shader.Define(stage, path + "/UV")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", T.String).Set("st")
            tex = UsdShade.Shader.Define(stage, path + "/Finish")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", T.Asset).Set(
                Sdf.AssetPath("../textures/drumkit.png")
            )
            tex.CreateInput("sourceColorSpace", T.Token).Set("sRGB")
            tex.CreateInput("st", T.Float2).ConnectToSource(
                reader.CreateOutput("result", T.Float2)
            )
            diffuse.ConnectToSource(tex.CreateOutput("rgb", T.Float3))
        mat.CreateSurfaceOutput().ConnectToSource(
            shader.CreateOutput("surface", T.Token)
        )


def unit(angle):
    return np.array([np.cos(angle), np.sin(angle), 0.0])


Z = np.array([0.0, 0.0, 1.0])


def turned(profile, n=24):
    return np.vstack(
        [r * unit(a) + z * Z for z, r in profile for a in np.arange(n) * 2 * np.pi / n]
    )


def rod(a, b, r, n=14):
    a, b = np.asarray(a), np.asarray(b)
    v = b - a
    rot = Rotation.align_vectors(v[None], Z[None])[0]
    return rot.apply(turned([(0, r), (np.linalg.norm(v), r)], n)) + a


def segments(prefix, profile, key, n=48):
    for k in range(n):
        yield (
            f"{prefix}_{k}",
            np.array(
                [
                    unit(a) * r + Z * z
                    for a in (k * 2 * np.pi / n, (k + 1) * 2 * np.pi / n)
                    for r, z in profile
                ]
            ),
            key,
        )


def ring(prefix, r, thickness, lo, hi, key):
    yield from segments(
        prefix, [(r, lo), (r, hi), (r + thickness, hi), (r + thickness, lo)], key
    )


def stick():
    # Turned from a single 406 mm blank. Butt at -152 mm, tip at +254 mm.
    yield "grip", turned([(-152, 5), (-151, 7), (-149, 8), (82, 8)], 24), "hickory"
    yield "shaft", turned([(82, 8), (142, 7.45), (184, 6.15), (234, 3.3)]), "hickory"
    yield "neck", turned([(234, 3.3), (237, 3.3)]), "hickory"
    yield (
        "olive",
        turned(
            [(237, 3.3), (240, 4.52), (245, 5.15), (249, 4.88), (252, 3.8), (254, 1.6)],
            40,
        ),
        "hickory",
    )


def tripod(top, direction):
    yield "column", rod(54 * Z, top * Z, 11), "chrome"
    yield "sleeve", rod(54 * Z, top * 0.57 * Z, 14), "steel"
    for j, h in enumerate((63, 184, top * 0.57, top - 20)):
        yield f"collar_{j}", rod((h - 8) * Z, (h + 8) * Z, 18), "chrome"
        yield f"key_{j}", rod(h * Z, h * Z + unit(direction) * 31, 4), "ink"
    for j in range(3):
        u = unit(direction + j * 2 * np.pi / 3)
        yield f"brace_{j}", rod(65 * Z, 82 * u + 102 * Z, 4), "steel"
        yield f"leg_{j}", rod(186 * Z, 168 * u + 14 * Z, 8), "chrome"
        yield f"foot_{j}", rod(168 * u, 168 * u + 24 * Z, 14), "felt"


def drum_frame(i, r, h, rot):
    depth = 145 if i == 0 else 408
    yield from ring("shell", r - 6, 6, -depth, -3, "maple")
    for j, z in enumerate((-depth, -13)):
        yield from ring(f"hoop{j}", r, 4, z, z + 17, "chrome")
        yield from ring(f"bead{j}", r + 4, 2, z + 2, z + 6, "steel")
    yield "resonant", turned([(-depth, r - 6), (-depth + 1, r - 6)], 48), "coating"
    for j in range(10):
        u = unit(j * np.pi / 5)
        for k, z in enumerate((-depth + 23, -64)):
            yield (
                f"lug_{j}_{k}",
                rod((r + 5) * u + Z * z, (r + 5) * u + Z * (z + 38), 9),
                "chrome",
            )
            yield (
                f"pad_{j}_{k}",
                rod((r + 3) * u + Z * (z - 2), (r + 3) * u + Z * (z + 40), 7),
                "ink",
            )
        yield (
            f"bolt_{j}",
            rod((r + 7) * u - Z * (depth - 8), (r + 7) * u + Z * 3, 3),
            "steel",
        )
        yield f"nut_{j}", rod((r + 7) * u - Z * 7, (r + 7) * u + Z * 5, 5, 6), "chrome"
    if i == 0:
        top = h - depth - 70
        for name, v, key in tripod(top, 0):
            yield name, (v - h * Z) @ rot, key
        for j in range(3):
            anchor = (r + 3) * unit(0.45 + 2 * j * np.pi / 3) - depth * Z
            yield f"basket_{j}", rod((top - h) * Z @ rot, anchor, 7), "chrome"
            yield f"clamp_{j}", rod(anchor - 9 * Z, anchor + 16 * Z, 10), "felt"
    else:
        for j in range(3):
            u = unit(-0.86 + 2 * j * np.pi / 3)
            start = (r + 7) * u - 245 * Z
            base = ((r + 23) * u - h * Z) @ rot
            yield f"bracket_{j}", rod(start - 50 * Z, start, 14), "steel"
            yield f"support_{j}", rod(start, base + 20 * Z @ rot, 7), "chrome"
            yield f"foot_{j}", rod(base, base + 33 * Z @ rot, 13), "felt"


def cymbal(r):
    # Continuous hollow bell and bowed sheet. Each annular sector is convex.
    profile = [
        (12, 0),
        (30, -3),
        (42, -11),
        (54, -20),
        (0.55 * r, -25),
        (0.82 * r, -30),
        (r, -35),
    ]
    yield "crown", turned([(-1.8, 12), (0, 12)], 96), "bronze"
    for j, ((a, z), (b, t)) in enumerate(pairwise(profile)):
        yield from segments(
            f"bow{j}", [(a, z), (a, z - 1.8), (b, t - 1.8), (b, t)], "bronze", 96
        )
    yield "washer", turned([(0, 12), (7, 12)]), "felt"
    yield "stud", turned([(7, 4), (19, 4)]), "steel"
    yield "nut", turned([(8, 8), (13, 8)], 6), "chrome"


def hardware(i, r, h, rot):
    if i < 2:
        yield from drum_frame(i, r, h, rot)
    else:
        for name, v, key in tripod(h - 26, 1.57):
            yield name, (v - h * Z) @ rot, key
        yield "tilter", rod(-28 * Z, -13 * Z, 11), "chrome"
        yield "seat", rod(-13 * Z, -2.55 * Z, 10), "felt"


def objects():
    for i, name in enumerate(STICKS):
        pos, rot = stick_start(i)
        yield name, pos, rot, 0.051, stick()
    for i, (name, (pos, r, tilt, mass, *_)) in enumerate(KIT.items()):
        rot = Rotation.from_euler("x", tilt, degrees=True).as_matrix()
        r *= 1000
        head = [("skin", turned([(-2, r - 9.5), (0, r - 9.5)], 60), "coating")]
        yield name, pos, rot, mass, head if i < 2 else cymbal(r)
        yield name + "_stand", pos, rot, 0, hardware(i, r, pos[2] * 1000, rot)


def studio_floor(stage):
    from pxr import Usd

    studio = Usd.Stage.Open(str(MODELS / "studio.usdc"))
    Sdf.CopySpec(
        studio.GetRootLayer(), "/World/Studio/Floor", stage.GetRootLayer(), "/Floor"
    )
    prim = stage.GetPrimAtPath("/Floor")
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(0, 0, -0.02500004))
    UsdPhysics.CollisionAPI.Apply(prim)
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)


def passive(stage, name, rot):
    pos, _, _, _, k, d, stop = KIT[name]
    path = "/suspension/" + name
    drum = name in PIECES[:2]
    if drum:
        joint = UsdPhysics.PrismaticJoint.Define(stage, path)
        joint.CreateAxisAttr("Z")
        joint.CreateLowerLimitAttr(-stop)
        joint.CreateUpperLimitAttr(0.005)
    else:
        joint = UsdPhysics.Joint.Define(stage, path)
        for axis in ("transX", "transY", "transZ", "rotZ", "rotX", "rotY"):
            limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
            free = axis in ("rotX", "rotY")
            limit.CreateLowAttr(-stop if free else 1)
            limit.CreateHighAttr(stop if free else -1)
    joint.CreateBody1Rel().SetTargets(["/" + name])
    joint.CreateLocalPos0Attr(Gf.Vec3f(*pos))
    q = Rotation.from_matrix(rot).as_quat()
    joint.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), Gf.Vec3f(*q[:3])))
    for axis in ("linear",) if drum else ("rotX", "rotY"):
        drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), axis)
        # USD expresses angular stiffness and damping per degree.
        scale = 1 if drum else np.pi / 180
        drive.CreateTypeAttr("force")
        drive.CreateTargetPositionAttr(0)
        drive.CreateTargetVelocityAttr(0)
        drive.CreateStiffnessAttr(k * scale)
        drive.CreateDampingAttr(d * scale)


def smooth(mesh, vertices, faces, key):
    """Share the surface normal across sector seams, keeping the cut rims crisp."""
    if key not in ("hickory", "bronze"):
        return
    points = vertices[faces]
    a, b, c = points.transpose(1, 0, 2)
    flat = np.cross(b - a, c - a)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True)
    normals = np.repeat(flat[:, None, :], 3, axis=1)
    radius = np.linalg.norm(points[:, :, :2], axis=2)
    radial = points[:, :, :2] / radius[:, :, None]
    if key == "bronze":
        # The slope of the bell blends into the shallower bow.
        sheet = np.abs(flat[:, 2]) > 0.5
        slope = np.interp(
            radius,
            [12, 30, 42, 54, 115, 170, 230],
            [0.08, 0.39, 0.71, 0.40, 0.09, 0.11, 0.13],
        )
        normals[sheet, :, :2] = (radial * slope[:, :, None])[sheet]
        normals[sheet, :, 2] = 1
        normals[sheet] *= np.sign(flat[sheet, 2, None, None])
        rim = (~sheet) & (np.abs((flat[:, :2] * radial[:, 0]).sum(1)) > 0.99)
        normals[rim, :, :2] = (
            radial[rim]
            * np.sign((flat[rim, :2] * radial[rim, 0]).sum(1))[:, None, None]
        )
    else:
        # The turned profile determines the surface tangent at each lathe ring.
        z, indices = np.unique(vertices[:, 2], return_index=True)
        r = np.linalg.norm(vertices[indices, :2], axis=1)
        slope = np.gradient(r, z)
        sides = abs(flat[:, 2]) < 0.99999
        normals[sides, :, :2] = radial[sides]
        normals[sides, :, 2] = -np.interp(points[sides, :, 2], z, slope)
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    mesh.CreateNormalsAttr(normals.reshape(-1, 3).astype("f"))
    mesh.SetNormalsInterpolation("faceVarying")


def texture(mesh, v, key):
    i = list(FINISH).index(key)
    if i >= 4:
        return
    x, y, z = v.T
    if key in ("maple", "hickory"):
        az = np.unwrap(np.arctan2(y, x)) / (2 * np.pi)
        if key == "maple":
            u, w = 0.5 + az, (z - z.min()) / np.ptp(z)
        else:
            u, w = (z + 152) / 406, 0.5 + az
    else:
        u, w = 0.5 + x / 470, 0.5 + y / 470
    st = np.stack((u, 1 - (i + 0.01 + 0.98 * np.clip(w, 0, 1)) / 4), axis=1)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", T.TexCoord2fArray, "vertex").Set(
        st.astype("f")
    )


def ready_pose(stage):
    """Display the same initial articulation as reset, even before Play."""
    from pxr import Usd

    model = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    robot = model.GetPrimAtPath("/revotron_bimanual")
    studio = Usd.Stage.Open(str(MODELS / "studio.usdc"))
    root = "/World/Robot/Model"
    cache = UsdGeom.XformCache()
    inverse = np.array(
        cache.GetLocalToWorldTransform(studio.GetPrimAtPath(root)).GetInverse()
    ).T
    home = {
        p.GetName(): np.asarray(cache.GetLocalToWorldTransform(p)).T
        for p in robot.GetChildren()
        if p.IsA(UsdGeom.Xform)
    }
    angles = {}
    for i, side in enumerate(SIDES):
        keys = [f"Joint{j}_{side[0].upper()}" for j in range(1, 8)]
        for digit in DIGITS:
            parts = ["CMP", "CMR"] if digit == "thumb" else ["MPR"]
            keys.extend(
                f"{side}_{digit}_{part}_joint" for part in parts + ["MCP", "PIP", "DIP"]
            )
        angles.update(zip(keys, np.r_[START[i], OPEN[i]], strict=True))
    children = {}
    for joint in robot.GetChild("joints").GetChildren():
        if joint.IsA(UsdPhysics.Joint):
            a = joint.GetRelationship("physics:body0").GetTargets()
            b = joint.GetRelationship("physics:body1").GetTargets()
            if a and b:
                children[b[0].name] = (a[0].name, joint)

    def forward(name):
        if name not in children:
            return home[name]
        parent, joint = children[name]
        world = forward(parent) @ np.linalg.inv(home[parent]) @ home[name]
        if joint.GetName() in angles:
            axis = joint.GetAttribute("physics:axis").Get() or "X"
            frame = joint.GetAttribute("physics:localRot1").Get()
            axis = Rotation.from_quat(
                [*frame.GetImaginary(), frame.GetReal()]
            ).as_matrix()[:, "XYZ".index(axis)]
            delta = angles[joint.GetName()] - np.deg2rad(
                joint.GetAttribute("state:angular:physics:position").Get()
            )
            world[:3, :3] = (
                world[:3, :3] @ Rotation.from_rotvec(axis * delta).as_matrix()
            )
        return world

    for name in children:
        if studio.GetPrimAtPath(root + "/" + name):
            m = inverse @ forward(name)
            prim = stage.OverridePrim(root + "/" + name)
            prim.CreateAttribute("xformOp:transform", T.Matrix4d, custom=False).Set(
                Gf.Matrix4d(m.T.tolist())
            )


def build(physics):
    stage = layer()
    if not physics:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        ready_pose(stage)
    materials(stage, physics)
    if physics:
        studio_floor(stage)
    for name, pos, rot, mass, parts in objects():
        path = ("/" if physics else "/World/Objects/") + name
        xf = UsdGeom.Xform.Define(stage, path)
        mat = Gf.Matrix4d(1).SetRotate(Gf.Matrix3d(rot.T.tolist()))
        xf.AddTransformOp().Set(mat.SetTranslateOnly(Gf.Vec3d(*pos)))
        root = xf.GetPrim()
        if physics and mass:
            body = UsdPhysics.RigidBodyAPI.Apply(root)
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(False)
            root.CreateAttribute(
                "physxRigidBody:disableGravity", T.Bool, custom=False
            ).Set(False)
            UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
            physx(root, "RigidBody", "sleepThreshold", 0.0)
            physx(root, "ContactReport", "threshold", 0.0)
            if name in PIECES:
                passive(stage, name, rot)
        for part, v, key in parts:
            hull = ConvexHull(v)
            faces = hull.simplices.copy()
            a, b, c = v[faces].transpose(1, 0, 2)
            flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
            faces[flip] = faces[flip, ::-1]
            vertices = v[hull.vertices]
            mesh = UsdGeom.Mesh.Define(stage, path + "/" + part)
            mesh.CreatePointsAttr((vertices * 0.001).astype("f"))
            indices = np.searchsorted(hull.vertices, faces)
            mesh.CreateFaceVertexIndicesAttr(indices.ravel())
            mesh.CreateFaceVertexCountsAttr([3] * len(faces))
            mesh.CreateSubdivisionSchemeAttr("none")
            prim = mesh.GetPrim()
            if physics:
                UsdPhysics.CollisionAPI.Apply(prim)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                    "convexHull"
                )
                physx(prim, "Collision", "contactOffset", 0.00025)
                physx(prim, "Collision", "restOffset", 0.0)
                material = (
                    "Kit"
                    if name not in STICKS
                    else "Grip"
                    if part == "grip"
                    else "Wood"
                )
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    UsdShade.Material.Get(stage, "/" + material),
                    materialPurpose="physics",
                )
            else:
                mesh.CreateDisplayColorAttr([FINISH[key][0]])
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    UsdShade.Material.Get(stage, "/World/Looks/Kit_" + key)
                )
                smooth(mesh, vertices, indices, key)
                texture(mesh, vertices, key)
    stage.GetRootLayer().Export(
        str(MODELS / ("drumkit_physics.usdc" if physics else "drumkit.usdc"))
    )


if __name__ == "__main__":
    artwork()
    build(True)
    build(False)
