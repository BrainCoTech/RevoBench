"""Build the hammer scene, with one source of truth for display and collision solids.

All workshop dimensions below are millimetres. The existing YCB scan is unchanged.
"""

from contextlib import chdir
from pathlib import Path

import numpy as np
import trimesh
from build_power_drill_board import solid_mesh
from build_common import MODELS, layer, mm, physx, xform
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

BOARD = (-120, 470, 822.65)
REST = (383, 470, 822.5)
FACE = np.array([-25.39613, 157.94383, 17.8962])
NORMAL = np.array([0.93123037, 0.36390394, -0.01959527])
AXIS = np.array([-0.36397382, 0.93140918, 0])
BASIS = np.stack((NORMAL, AXIS, np.cross(NORMAL, AXIS)))
# Park the striking face flat on the bench with the butt on a bench block.
ROT = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]]) @ BASIS
START = np.array([40, 470, 823.5]) - ROT @ FACE
TIP = 84


def bevel(size, cut):
    corners = np.array(trimesh.creation.box(size).vertices)
    points = corners[:, None] - np.sign(corners[:, None]) * np.eye(3) * cut
    return trimesh.convex.convex_hull(points.reshape(-1, 3) + (0, 0, size[2] / 2))


def blank():
    # Partition the stock into convex pieces around a real pilot hole. No board
    # triangles close the hole, even in the collision stage.
    stock = bevel((180, 138, 102), 4)
    hull = list(ConvexHull(stock.vertices).equations)
    bottom = HalfspaceIntersection(
        np.array(hull + [[0, 0, 1, -10]]), np.array([0, 0, 5])
    )
    yield "board/sole", trimesh.convex.convex_hull(bottom.intersections), "ash"
    for i in range(16):
        a = np.pi * i / 8
        planes = hull + [[0, 0, -1, 10]]
        for theta, offset in (
            (a, 4.05),
            (a + 7 * np.pi / 16, 0),
            (a - 7 * np.pi / 16, 0),
        ):
            normal = np.array([np.cos(theta), np.sin(theta), 0])
            planes.append(np.r_[-normal, offset])
        inside = np.array([40 * np.cos(a), 40 * np.sin(a), 51])
        vertices = HalfspaceIntersection(np.array(planes), inside).intersections
        part = trimesh.convex.convex_hull(vertices)
        yield f"board/stock_{i:02}", part, "ash"
    yield "rest/block", bevel((54, 82, 50.2), 3), "ash"


def turned(profile):
    angle = np.arange(32) * np.pi / 16
    rings = [
        np.column_stack((r * np.cos(angle), r * np.sin(angle), np.full_like(angle, z)))
        for z, r in profile
    ]
    return trimesh.convex.convex_hull(np.vstack(rings))


def hardware():
    yield "nail/shank", turned([(0, 0.05), (10, 3.8), (88, 3.8)]), "zinc"
    yield "nail/fillet", turned([(88, 3.8), (90, 5.6)]), "zinc"
    yield "nail/head", turned([(90, 9), (90.7, 10), (93.1, 10), (94, 9)]), "steel"


def grain(rng, shape, end=False):
    """Flat-sawn fibres, earlywood pores and exposed annual rings."""
    y, x = np.indices(shape, dtype=np.float32) / 8

    def noise(rows, cols):
        rough = rng.standard_normal((rows, cols)).astype("f")
        return np.array(
            Image.fromarray(rough).resize(shape[::-1], Image.Resampling.BICUBIC)
        )

    if end:
        r = np.hypot(x - 54, y + 18) + 0.4 * noise(8, 8)
        fibres = 3 * noise(260, 290)
        pores = noise(420, 560)
        base = (174, 117, 70)
    else:
        knot = np.exp(-(((x - 38) / 16) ** 2) - ((y - 44) / 7) ** 2)
        r = (
            y
            + 1.8 * np.sin(0.052 * x + y / 17)
            + 0.6 * noise(12, 6)
            + 0.25 * noise(40, 12)
            + 7 * knot
        )
        fibres = 6 * noise(460, 10) + 3 * noise(920, 44) - 33 * knot
        pores = noise(680, 96)
        base = (204, 151, 92)
    wave = 0.29 * r + 0.58 * np.sin(0.10 * r) + 0.45 * np.sin(r * 0.039)
    late = np.exp(-(((wave % 1 - 0.67) / 0.092) ** 2))
    texture = (
        fibres
        + 6 * noise(24, 6)
        + 4 * noise(*shape)
        + 6 * np.sin(2 * np.pi * wave)
        - late * 16
        - 32 * np.maximum(pores - 1.15, 0) * (0.25 + late)
    )
    return np.clip(base + texture[..., None] * [1, 1.1, 0.88], 0, 255).astype("uint8")


def texture():
    rng = np.random.default_rng(48)
    atlas = np.zeros((2048, 2688, 3), dtype=np.uint8)
    atlas[:, :1536] = grain(rng, (2048, 1536))
    atlas[:1024, 1536:] = grain(rng, (1024, 1152), end=True)
    y, x = np.indices((1024, 1152))
    # Galvanised shank and the crosshatched crown of the forged head.
    noise = rng.normal(0, 7, x.shape)
    freckles = rng.normal(0, 12, (256, 288)).repeat(4, 0).repeat(4, 1)
    forged = np.minimum((x + y) % 42, (x - y) % 42)
    tone = noise + freckles - (x < 570) * (forged < 6) * 65
    atlas[1024:, 1536:] = np.clip([196, 201, 207] + tone[..., None], 0, 255)
    Image.fromarray(atlas).save(
        "../textures/hammer_workshop.jpg", quality=95, subsampling=0
    )


def finish(stage, name, metal, rough):
    path = "/work/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    t = Sdf.ValueTypeNames
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", t.Float).Set(rough)
    shader.CreateInput("metallic", t.Float).Set(metal)
    reader = UsdShade.Shader.Define(stage, path + "/ST")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", t.String).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Atlas")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", t.Asset).Set(
        Sdf.AssetPath("../textures/hammer_workshop.jpg")
    )
    tex.CreateInput("sourceColorSpace", t.Token).Set("sRGB")
    tex.CreateInput("st", t.Float2).ConnectToSource(
        reader.CreateOutput("result", t.Float2)
    )
    shader.CreateInput("diffuseColor", t.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", t.Float3)
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", t.Token))
    return mat


def texels(name, normal, face):
    x, y, z = face.T
    if name.startswith("nail"):
        if name.endswith("head") and normal[2] > 0.7:
            return 1824 + 26 * x, 1500 + 26 * y
        return 2390 + 24 * (x if abs(normal[1]) > 0.7 else y), 2000 - 10 * z
    if abs(normal[2]) > 0.65:
        return 768 + 8 * x, 590 + 8 * y
    if abs(normal[0]) > 0.7:
        return 2112 + 8 * y, 950 - 8 * z
    return 768 + 8 * x, 2020 - 8 * z


def visuals():
    stage = layer()
    root = xform(stage, "/work", (0, 0, 0))
    stage.SetDefaultPrim(root)
    for name, xyz in (
        ("board", BOARD),
        ("nail", np.add(BOARD, (0, 0, TIP))),
        ("rest", REST),
    ):
        part = xform(stage, "/work/" + name, xyz)
        if name != "rest":
            UsdGeom.Xformable(part).AddOrientOp().Set(Gf.Quatf(1))
    mats = {
        "ash": finish(stage, "Ash", 0, 0.54),
        "zinc": finish(stage, "Zinc", 0.76, 0.33),
        "steel": finish(stage, "Steel", 0.84, 0.42),
    }
    for name, solid, surface in (*blank(), *hardware()):
        mesh = solid_mesh(stage, "/work/" + name, solid)
        uv = np.vstack(
            [
                np.column_stack(texels(name, n, tri))
                for n, tri in zip(solid.face_normals, solid.triangles, strict=True)
            ]
        )
        uv /= (2688, 2048)
        uv[:, 1] = 1 - uv[:, 1]
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
        )
        st.Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mats[surface])
    stage.GetRootLayer().Export("hammer_nail_board.usdc")


def material(stage, name, coefficients):
    mat = UsdShade.Material.Define(stage, "/" + name)
    surface = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    surface.CreateStaticFrictionAttr(coefficients[0])
    surface.CreateDynamicFrictionAttr(coefficients[1])
    surface.CreateRestitutionAttr(0)
    return mat


def collision(prim, mat, approximation="convexHull"):
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(approximation)
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, materialPurpose="physics")


def body(prim, mass):
    api = UsdPhysics.RigidBodyAPI.Apply(prim)
    api.CreateKinematicEnabledAttr(False)
    api.CreateRigidBodyEnabledAttr(True)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    physx(prim, "RigidBody", "sleepThreshold", 0.0)
    physx(prim, "ContactReport", "threshold", 0.0)
    prim.CreateAttribute(
        "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False
    ).Set(False)


def hammer(prim):
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(mm(START))
    x, y, z, w = Rotation.from_matrix(ROT).as_quat()
    xf.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
    xf.AddScaleOp().Set(Gf.Vec3f(1.2))


def physics():
    stage = layer()
    wood = material(stage, "Wood", (0.68, 0.52))
    zinc = material(stage, "Zinc", (0.30, 0.24))
    grip = material(stage, "Grip", (0.95, 0.85))
    table = stage.DefinePrim("/Table")
    table.GetReferences().AddReference("./stack_blocks_physics.usdc", "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    tool = UsdGeom.Xform.Define(stage, "/hammer").GetPrim()
    stage.DefinePrim("/hammer/geometry").GetReferences().AddReference(
        "./hammer.usdc", "/textured/geometry"
    )
    hammer(tool)
    body(tool, 0.60)
    tool.CreateAttribute(
        "physxRigidBody:enableSpeculativeCCD", Sdf.ValueTypeNames.Bool, False
    ).Set(True)
    # Composite inertia of a 420 g head and 180 g shaft, in the scan frame.
    mp = UsdPhysics.MassAPI(tool)
    center = FACE + BASIS.T @ np.array([-77, -78, -0.5])
    mp.CreateCenterOfMassAttr(Gf.Vec3f(mm(center / 1.2)))
    mp.CreateDiagonalInertiaAttr(Gf.Vec3f(0.0063, 0.00087, 0.0071))
    x, y, z, w = Rotation.from_matrix(BASIS.T).as_quat()
    mp.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))
    mesh = stage.GetPrimAtPath("/hammer/geometry/mesh")
    collision(mesh, grip, "convexDecomposition")
    for name, value in (
        ("hullVertexLimit", 64),
        ("maxConvexHulls", 256),
        ("shrinkWrap", True),
        ("voxelResolution", 1000000),
    ):
        dtype = (
            Sdf.ValueTypeNames.Bool
            if isinstance(value, bool)
            else Sdf.ValueTypeNames.Int
        )
        mesh.CreateAttribute(
            "physxConvexDecompositionCollision:" + name, dtype, False
        ).Set(value)

    work = stage.DefinePrim("/nail_board")
    work.GetReferences().AddReference("./hammer_nail_board.usdc")
    board, nail, rest = (work.GetChild(key) for key in ("board", "nail", "rest"))
    body(board, 1.74)
    body(nail, 0.040)
    for part in (board, nail, rest):
        for prim in part.GetChildren():
            collision(prim, zinc if part == nail else wood)
    UsdPhysics.ArticulationRootAPI.Apply(board)
    physx(board, "Articulation", "sleepThreshold", 0.0)
    for prop, count in (
        ("solverPositionIterationCount", 96),
        ("solverVelocityIterationCount", 4),
    ):
        board.CreateAttribute(
            "physxArticulation:" + prop, Sdf.ValueTypeNames.Int, False
        ).Set(count)
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/nail_board/pilot")
    joint.CreateBody0Rel().SetTargets([board.GetPath()])
    joint.CreateBody1Rel().SetTargets([nail.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, TIP / 1000))
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(-0.070)
    joint.CreateUpperLimitAttr(0)
    joint.CreateCollisionEnabledAttr(False)
    # Passive press fit. Static/dynamic effort in N, viscous coefficient in N s/m.
    # A stationary nail needs no drive, velocity clamp or gravity compensation.
    p = joint.GetPrim()
    p.AddAppliedSchema("PhysxJointAxisAPI:linear")
    for attr, value in (
        ("staticFrictionEffort", 8),
        ("dynamicFrictionEffort", 5),
        ("viscousFrictionCoefficient", 3),
    ):
        p.CreateAttribute(
            "physxJointAxis:linear:" + attr, Sdf.ValueTypeNames.Float, False
        ).Set(value)
    stage.GetRootLayer().Export("hammer_physics.usdc")


def scene():
    path = Path("../scenes/hammer.usda")
    stage = Usd.Stage.Open(str(path))
    hammer(stage.GetPrimAtPath("/World/Objects/hammer_pair_hammer"))
    stage.GetRootLayer().Save()
    path.write_bytes(path.read_bytes().rstrip() + b"\n")


if __name__ == "__main__":
    with chdir(MODELS):
        texture()
        visuals()
        physics()
        scene()
