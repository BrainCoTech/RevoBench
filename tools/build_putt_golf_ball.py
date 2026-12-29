"""Build a free mallet putter, a flat practice green and an open, lined cup.

Run with PYTHONPATH=src. All dimensions below are millimetres. Each solid
is authored once for both layers. Paint, milling and pile are surface detail.
"""

import numpy as np
import trimesh
from build_common import layer, physx
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_putt_golf_ball import (
    ADDRESS,
    BACKING,
    BALL,
    BODIES,
    CUP_R,
    CUP_X,
    DEPTH,
    FACE_X,
    GRIP,
    GRIP_ENDS,
    HALF_WIDTH,
    HEIGHT,
    MASSES,
    METAL,
    MODELS,
    ORIGIN,
    PARK,
    RADIUS,
    SECTORS,
    START,
    TASK,
    TRIM,
    TURF,
    WOOD,
    X_EXTENT,
    paddle_section,
)

ROOT = MODELS.parent
SCAN = "proposal_65_book_ramp_ball"
SIZE = np.array([X_EXTENT[1] - X_EXTENT[0], 2 * HALF_WIDTH])
XY_MIN = np.array([X_EXTENT[0], -HALF_WIDTH])
ATLAS = (2048, 1024)
TOP_ROWS = 832


def finish(name, color):
    path = ROOT / "textures" / f"{TASK}_{name}.png"
    Image.fromarray(color.clip(0, 255).astype("uint8")).save(path, optimize=True)


def textures():
    rng = np.random.default_rng(52)
    # Short variegated fibres, nap, bound edges and printed distance ticks.
    w, h = ATLAS
    row, col = np.mgrid[:h, :w]
    x = (col + 0.5) * SIZE[0] / w + XY_MIN[0]
    y = HALF_WIDTH - (row + 0.5) * SIZE[1] / TOP_ROWS
    noise = rng.standard_normal((h, w))
    fibre = gaussian_filter(noise, (0.45, 0.88))
    tone = 1 + 0.068 * noise + 0.19 * fibre + 0.42 * gaussian_filter(noise, 6)
    tone += 0.027 * np.tanh(3 * np.sin((x + 4) * np.pi / 82))
    rgb = tone[..., None] * [52, 104, 63] + noise[..., None] * [4, 1, 2]
    edge = np.minimum(HALF_WIDTH - abs(y), np.minimum(x - X_EXTENT[0], X_EXTENT[1] - x))
    rgb[edge < 6] *= [0.55, 0.63, 0.72]
    seam = (abs(edge - 3) < 0.45) & ((x + y) % 4 < 2.6)
    rgb[seam] *= 1.7
    ring = np.hypot(x - CUP_X, y)
    rgb[ring < CUP_R + 3.2] = [226, 232, 222]
    ink = (abs(y) > 137) & (abs(y) < 147) & (x >= CUP_X) & (x <= 282)
    marks = (abs(x - CUP_X + 0.5) % 50 < 1) & ((abs(y) > 142) | ((x - CUP_X + 1) % 100 < 2))
    rgb[ink & marks] = [207, 221, 180]
    # A printed starting cross, broken target line and two short square-up marks.
    lane = (x > CUP_X + CUP_R + 18) & (x < START - 36)
    rgb[lane & (abs(y) < 1.1) & ((x - START) % 44 < 21)] = [187, 209, 171]
    rgb[(abs(x - START) < 1) & (abs(y) < 23)] = [229, 232, 207]
    rgb[(abs(x - START) < 24) & (abs(y) < 1)] = [229, 232, 207]
    rgb[(abs(x - START - RADIUS) < 1.3) & (abs(abs(y) - 73) < 13)] = [231, 185, 112]
    # The side strip, white inside wall and cup floor share this atlas.
    rgb[TOP_ROWS:] = [26, 55, 47] * (1 + 0.10 * noise[TOP_ROWS:, :, None])
    rgb[TOP_ROWS + 3 : TOP_ROWS + 10] *= [1.55, 1.64, 1.3]
    rgb[TOP_ROWS + 114 : TOP_ROWS + 118] *= 0.55
    rgb[TOP_ROWS + 118 :] = [31, 37, 39]
    rgb[-8:, :16] = [222, 228, 221]
    finish("turf", rgb)

    row, col = np.mgrid[:2048, :512]
    u, v = col / 512, row / 2048
    line = np.minimum(abs((u * 22 + v * 82) % 1 - 0.5), abs((u * 22 - v * 82) % 1 - 0.5))
    tile = (0.85 + line * 0.95 + 0.07 * rng.standard_normal(u.shape))[..., None]
    sleeve = tile * [31, 40, 49]
    band = np.minimum(v, 1 - v)
    sleeve[band < 0.043] = [36, 45, 53]
    sleeve[(abs(band - 0.025) < 0.004) | (abs(band - 0.014) < 0.002)] = [198, 113, 56]
    # The flat has a bright registration stripe between two narrow brass rules.
    centre = abs(u - 0.5)
    sleeve[(centre < 0.016) & (band > 0.034)] = [243, 241, 212]
    sleeve[(abs(centre - 0.093) < 0.006) & (band > 0.036)] = [231, 144, 65]
    finish("rubber", sleeve)

    row, col = np.mgrid[:512, :1024]
    grain = rng.normal(0, 4, row.shape) + rng.normal(0, 3, (512, 1))
    metal = grain[..., None] + [175, 186, 192]
    # Horizontal milled insert and a single sightline on the crown.
    insert = (abs(col - 512) < 367) & (abs(row - 126) < 82)
    metal[insert] *= [0.32, 0.36, 0.41]
    metal[insert & (row % 9 < 2)] *= 1.65
    metal[(row > 265) & (abs(col - 512) < 11)] = [44, 53, 62]
    metal[(row > 265) & (abs(col - 512) < 5)] = [240, 140, 60]
    for center in (113, 911):
        r = np.hypot(col - center, row - 410)
        metal[r < 56] = [62, 72, 81]
        metal[r < 46] = [196, 125, 79]
        metal[r < 30] = [136, 75, 49]
        metal[(r < 20) & (abs(row - 410) < 5)] = [48, 53, 54]
    finish("milled", metal)


def prism(outline, bottom, top):
    xy = np.asarray(outline)
    low = np.column_stack((xy, np.full(len(xy), bottom)))
    return trimesh.convex.convex_hull(np.vstack([low, low + [0, 0, top - bottom]]))


def uv_turf(mesh):
    xyz = mesh.triangles
    uv = (xyz[:, :, :2] - XY_MIN) / SIZE
    uv[:, :, 1] = 1 - (1 - uv[:, :, 1]) * TOP_ROWS / ATLAS[1]
    side = mesh.face_normals[:, 2] < 0.99
    uv[side, :, 0] = ((xyz[side, :, 0] + xyz[side, :, 1]) / 1400 + 0.5).clip(0.02, 0.99)
    uv[side, :, 1] = 1 - (TOP_ROWS + 1.5 - xyz[side, :, 2] * 2.35) / ATLAS[1]
    r = np.linalg.norm(xyz[:, :, :2] - [CUP_X, 0], axis=2)
    lining = r.max(1) < CUP_R + 0.25
    uv[lining] = [0.004, 0.004]
    return uv


def cabinet():
    # Recess the plinth and put the four mitred rails below the playing plane.
    a, b = X_EXTENT
    w = HALF_WIDTH
    inner = np.array([[a, -w], [b, -w], [b, w], [a, w]])
    outward = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    outer = inner + TRIM * outward
    # The two feet straddle the robot's floor plate. The cabinet bridges
    # over its 20 mm upper surface with a further 35 mm of air underneath.
    centre = -ORIGIN[0] * 1000
    for name, x0, x1 in (("plinth", a + 18, centre - 165), ("foot", centre + 165, b - 18)):
        corners = [(x, y) for x in (x0, x1) for y in (18 - w, w - 18)]
        yield name, prism(corners, -HEIGHT, -HEIGHT + 55), "charcoal", BACKING, None
    core = prism(outer - 3 * outward, -HEIGHT + 55, -57.5)
    yield "cabinet", core, "walnut", WOOD, wood_uv(core)
    for i in range(4):
        rail = prism([inner[i - 1], inner[i], outer[i], outer[i - 1]], -57.5, -2)
        yield f"rail_{i}", rail, "walnut", WOOD, wood_uv(rail)


def wood_uv(mesh):
    x, y, z = mesh.triangles.transpose(2, 0, 1)
    normal = abs(mesh.face_normals)
    u = np.where(normal[:, 0:1] > 0.9, y + 320, x - X_EXTENT[0] + 20)
    v = np.where(normal[:, 2:3] > 0.9, y + 255, z + HEIGHT + 25)
    return np.stack((u / 1320, v / 520), axis=2)


def green():
    # Each flat sector extends to the cabinet edge. The entire putt, from
    # address to the tangent at the lip, crosses no internal seam.
    yield from cabinet()
    x0, x1 = X_EXTENT
    w = HALF_WIDTH
    corners = np.array([[x0, -w], [x1, -w], [x1, w], [x0, w]])
    backing = prism(corners, -57.5, -DEPTH)
    yield "backing", backing, "turf", BACKING, uv_turf(backing)

    centre = np.array([CUP_X, 0])
    theta = np.linspace(-np.pi / 4, 7 * np.pi / 4, SECTORS + 1)
    dirs = np.column_stack([np.cos(theta), np.sin(theta)])
    inner = centre + dirs * CUP_R / np.cos(np.pi / SECTORS)
    limits = np.where(dirs > 0, [x1 - CUP_X, w], [x0 - CUP_X, -w])
    distance = (limits / dirs).min(1)
    outer = centre + dirs * distance[:, None]
    angles = np.arctan2(corners[:, 1], corners[:, 0] - CUP_X)
    angles[angles < theta[0]] += 2 * np.pi
    for i in range(SECTORS):
        # Include a rectangle corner when the sector straddles it. This is
        # the intersection of the sector, a tangent half-plane and the deck.
        extra = corners[(angles > theta[i]) & (angles < theta[i + 1])]
        tile = prism([inner[i], inner[i + 1], outer[i + 1], outer[i], *extra], -DEPTH, 0)
        name = "fairway" if i == SECTORS // 8 else f"cup_{i:02}"
        yield name, tile, "turf", TURF, uv_turf(tile)


def putter():
    # A milled 3 mm insert seats against the flat front of the mallet.
    front = FACE_X + 3
    face = prism([(x, y) for x in (FACE_X, front) for y in (-48, 48)], 2, 26)
    _, y, z = face.triangles.transpose(2, 0, 1)
    face.vertices = ADDRESS.inv().apply(face.vertices)
    yield "face", face, "milled", METAL, np.stack((0.5 + y / 104, 0.5 + z / 56), axis=2)
    side = [
        (front, -49),
        (front, 49),
        (-12, 52),
        (10, 52),
        (20, 44),
        (27, 29),
        (27, -29),
        (20, -44),
        (10, -52),
        (-12, -52),
    ]
    corners = np.array([[x, y, z] for x, y in side for z in (1.5, 26.5)])
    bevel = np.array([[x * 0.92, y * 0.97, z] for x, y in side for z in (0, 28)])
    head = trimesh.convex.convex_hull(np.vstack((corners, bevel)))
    x, y, z = head.triangles.transpose(2, 0, 1)
    u = 0.5 + y / 104
    v = np.where(head.face_normals[:, 0:1] < -0.99, 0.5 + z / 56, (27 - x) / 90)
    head.vertices = ADDRESS.inv().apply(head.vertices)
    yield "head", head, "milled", METAL, np.stack((u, v), axis=2)

    low, high = GRIP_ENDS
    for name, r, start, stop, look in [
        ("hosel", 7, 27, 45, "gunmetal"),
        ("shaft", 4.6, 45, low - 4, "chrome"),
        ("collar", 6, low - 4, low, "copper"),
    ]:
        mesh = trimesh.creation.cylinder(r, stop - start, sections=48)
        mesh.apply_translation([0, 0, (start + stop) / 2])
        yield name, mesh, look, METAL, None

    # Place the seam on the round back. Arc length keeps the sightline
    # straight and the diamond knurl the same size around the corners.
    section = np.roll(paddle_section(), -12, axis=0)
    mesh = prism(section, low, high)
    perimeter = np.linalg.norm(np.diff(section, axis=0, append=section[:1]), axis=1)
    s = np.cumsum(np.r_[0, perimeter[:-1]]) / perimeter.sum()
    uv_index = {tuple(xy): value for xy, value in zip(section, s, strict=True)}
    u = np.array([uv_index[tuple(xy)] for xy in mesh.vertices[:, :2]])[mesh.faces]
    u[(np.ptp(u, axis=1)[:, None] > 0.5) & (u < 0.25)] += 1
    uv = np.stack((u, (mesh.triangles[:, :, 2] - low) / (high - low)), axis=2)
    yield "grip", mesh, "rubber", GRIP, uv


def ball():
    # Keep 058_golf_ball's scan topology, printed markings, UVs and normals.
    # Project each vertex onto the exact sphere used by the contact solver.
    stage = Usd.Stage.Open(str(MODELS / f"{SCAN}.usdc"))
    scan = stage.GetPrimAtPath("/World/Objects/golf/scan")
    points = np.asarray(scan.GetAttribute("points").Get(), dtype=float)
    points *= RADIUS / np.linalg.norm(points, axis=1, keepdims=True)
    faces = np.asarray(scan.GetAttribute("faceVertexIndices").Get()).reshape(-1, 3)
    mesh = trimesh.Trimesh(
        points, faces, vertex_normals=scan.GetAttribute("normals").Get(), process=False
    )
    uv = np.asarray(scan.GetAttribute("primvars:st").Get())[faces]
    yield "sphere", mesh, "ball", BALL, uv


def paint(stage, name):
    path = "/World/Looks/" + name
    if stage.GetPrimAtPath(path):
        return UsdShade.Material.Get(stage, path)
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    color = shader.CreateInput("diffuseColor", types.Color3f)
    solid = {
        "gunmetal": (0.05, 0.07, 0.09),
        "chrome": (0.65, 0.7, 0.75),
        "copper": (0.86, 0.42, 0.17),
        "charcoal": (0.028, 0.035, 0.041),
    }
    if name in solid:
        color.Set(Gf.Vec3f(*solid[name]))
    else:
        atlas = {"ball": SCAN + "_golf", "walnut": "desk_drawer_walnut"}.get(
            name, TASK + "_" + name
        )
        reader = UsdShade.Shader.Define(stage, path + "/read")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", types.String).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/atlas")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", types.Asset).Set(Sdf.AssetPath(f"../textures/{atlas}.png"))
        tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
        tex.CreateInput("st", types.Float2).ConnectToSource(
            reader.CreateOutput("result", types.Float2)
        )
        color.ConnectToSource(tex.CreateOutput("rgb", types.Float3))
    roughness = {
        "turf": 0.96,
        "rubber": 0.75,
        "ball": 0.46,
        "chrome": 0.2,
        "walnut": 0.51,
        "charcoal": 0.84,
    }
    shader.CreateInput("roughness", types.Float).Set(roughness.get(name, 0.33))
    shader.CreateInput("metallic", types.Float).Set(
        0.72 if name in ("chrome", "copper", "gunmetal", "milled") else 0
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", types.Token))
    return mat


def collider(prim, surface):
    stage = prim.GetStage()
    path = (
        "/"
        + {
            GRIP: "Grip",
            BALL: "Ball",
            METAL: "Steel",
            TURF: "Turf",
            BACKING: "Base",
            WOOD: "Wood",
        }[surface]
    )
    if not stage.GetPrimAtPath(path):
        mat = UsdShade.Material.Define(stage, path)
        props = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        props.CreateStaticFrictionAttr(surface[0])
        props.CreateDynamicFrictionAttr(surface[1])
        props.CreateRestitutionAttr(surface[2])
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    binding = UsdShade.MaterialBindingAPI.Apply(prim)
    binding.Bind(UsdShade.Material.Get(stage, path), materialPurpose="physics")


def shape(stage, parent, label, mesh, look, surface, uv, physical):
    path = parent + "/" + label
    if physical and label in ("plinth", "cabinet", "backing"):
        box = UsdGeom.Cube.Define(stage, path)
        box.CreateSizeAttr(1)
        box.AddTranslateOp().Set(Gf.Vec3d(*(mesh.bounds.mean(0) / 1000)))
        box.AddScaleOp().Set(Gf.Vec3f(*(mesh.extents / 1000)))
        collider(box.GetPrim(), surface)
        if label == "backing":
            # The rubber backing is also the flat cup floor. A finite contact
            # patch resists spin about its normal. The playing surface and
            # vertical liner retain the standard point contact.
            physx(box.GetPrim(), "Collision", "minTorsionalPatchRadius", 0.001)
            physx(box.GetPrim(), "Collision", "torsionalPatchRadius", 0.001)
        return
    if physical and label == "sphere":
        sphere = UsdGeom.Sphere.Define(stage, path)
        sphere.CreateRadiusAttr(RADIUS / 1000)
        collider(sphere.GetPrim(), surface)
        return
    part = UsdGeom.Mesh.Define(stage, path)
    part.CreatePointsAttr(Vt.Vec3fArray.FromNumpy((mesh.vertices / 1000).astype("f")))
    part.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh.faces.ravel().astype("i")))
    part.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh.faces)))
    part.CreateSubdivisionSchemeAttr("none")
    prim = part.GetPrim()
    if physical:
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
        prim.CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, False
        ).Set(128)
        collider(prim, surface)
    else:
        if uv is not None:
            UsdGeom.PrimvarsAPI(part).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            ).Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2).astype("f")))
        if label == "sphere":
            part.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(mesh.vertex_normals.astype("f")))
            part.SetNormalsInterpolation("vertex")
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(paint(stage, look))


def club_inertia(inertia, parts):
    # The face, head, neck, hollow shaft, ferrule and grip have different densities.
    # Integrate each volume about the common COM, in kg mm^2.
    masses = np.array([0.026, 0.176, 0.008, 0.016, 0.002, 0.037])
    assert np.isclose(masses.sum(), MASSES[0])
    meshes = [p[1] for p in parts]
    center = np.average([m.center_mass for m in meshes], axis=0, weights=masses)
    tensor = np.zeros((3, 3))
    for m, mass in zip(meshes, masses, strict=True):
        d = m.center_mass - center
        tensor += mass * (m.moment_inertia / m.volume + np.eye(3) * (d @ d) - np.outer(d, d))
    diag, axes = np.linalg.eigh(tensor)
    axes[:, 2] *= np.linalg.det(axes)
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    inertia.CreateCenterOfMassAttr(Gf.Vec3f(*(center * 1e-3)))
    inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(*(diag * 1e-6)))
    inertia.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))


def build(physical):
    stage = layer()
    if physical:
        # Use exactly the visible studio floor, including its support at z=0.
        studio = Usd.Stage.Open(str(MODELS / "studio.usdc"))
        floor = studio.GetPrimAtPath("/World/Studio/Floor")
        Sdf.CopySpec(studio.GetRootLayer(), floor.GetPath(), stage.GetRootLayer(), "/Floor")
        collider(stage.GetPrimAtPath("/Floor"), WOOD)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    prefix = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, prefix)
    starts = [(PARK, 0, 0), (START, 0, RADIUS), (0, 0, 0)]
    for name, mass, start, factory in zip(
        BODIES, MASSES, starts, (putter, ball, green), strict=True
    ):
        path = prefix + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        xyz = Gf.Vec3d(*(ORIGIN + np.array(start) / 1000))
        parts = list(factory())
        rotation = ADDRESS if name == "putter" else Rotation.identity()
        x, y, z, w = rotation.as_quat()
        if physical:
            obj.AddTranslateOp().Set(xyz)
            obj.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, x, y, z))
            prim = obj.GetPrim()
            body = UsdPhysics.RigidBodyAPI.Apply(prim)
            body.CreateRigidBodyEnabledAttr(True)
            body.CreateKinematicEnabledAttr(False)
            inertia = UsdPhysics.MassAPI.Apply(prim)
            inertia.CreateMassAttr(mass)
            if name == "putter":
                club_inertia(inertia, parts)
            prim.CreateAttribute(
                "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False
            ).Set(False)
            physx(prim, "RigidBody", "sleepThreshold", 0.0)
            physx(prim, "ContactReport", "threshold", 0.0)
        else:
            obj.AddTransformOp().Set(
                Gf.Matrix4d().SetRotate(Gf.Quatd(w, x, y, z)).SetTranslateOnly(xyz)
            )
        for part in parts:
            shape(stage, path, *part, physical)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    out.Export(str(MODELS / (TASK + ("_physics" if physical else "") + ".usdc")))


def scene():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    stage.OverridePrim("/World/Table").SetActive(False)
    # Fill the space between the wrists and the front of the grip.
    light = UsdLux.RectLight.Define(stage, "/World/GripFill")
    light.CreateWidthAttr(0.13)
    light.CreateHeightAttr(0.20)
    light.CreateIntensityAttr(1350)
    light.AddTransformOp().Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(-0.173, 0.567, 0.95), Gf.Vec3d(0.002, 0.197, 0.69), Gf.Vec3d(0, 0, 1))
        .GetInverse()
    )
    views = [
        ("Overview", [-1.21, 2.58, 1.53], [-0.18, 0.13, 0.63], 18.5),
        ("Detail", [0.45, 2.10, 1.37], [-0.22, 0.22, 0.72], 19),
        ("Profile", [2.34, 0.31, 1.06], [0, 0.02, 0.74], 18.5),
        ("Impact", [-0.163, 0.847, 0.37], [-0.008, 0.391, 0.195], 33),
        ("Grip", [-0.001, 0.798, 0.905], [-0.001, 0.198, 0.674], 21.25),
        ("GripTop", [-0.005, 0.505, 1.458], [-0.005, 0.194, 0.688], 27),
        ("GripSide", [-0.005, 0.069, 0.605], [-0.005, 0.197, 0.665], 4.07),
        ("Roll", [-0.433, 1.347, 1.00], [-0.393, 0.391, 0.165], 26),
        ("Final", [-0.703, 0.585, 0.625], [-0.779, 0.391, 0.145], 43),
    ]
    for name, eye, look, lens in views:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(lens)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        up = Gf.Vec3d(0, 1, 0) if name == "GripTop" else Gf.Vec3d(0, 0, 1)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), up)
            .GetInverse()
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
    path = ROOT / "scenes" / f"{TASK}.usda"
    path.write_text(out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    textures()
    build(True)
    build(False)
    scene()
