"""Build the wok, cuts, bowl and turner. Run with usd-core, NumPy, SciPy, Pillow and trimesh.

Dimensions are millimetres until export. Each solid is a closed convex polyhedron.
The visual meshes concatenate those solids by finish, keeping their exact triangles.
"""

from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"
TABLE = 822.5
PAN = np.array([-76, 494, TABLE + 0.35])
FOOD = ("beef", "pork", "potato", "carrot", "shiitake")
FRICTION = {
    "seasoned": (0.28, 0.22),
    "steel": (0.25, 0.20),
    "brass": (0.32, 0.24),
    "walnut": (0.95, 0.85),
    "porcelain": (0.56, 0.43),
    **{name: (0.50, 0.40) for name in FOOD},
}
DENSITY = {"seasoned": 7800, "steel": 7850, "brass": 8400, "walnut": 760, "porcelain": 2350}
SECTORS = 60
THETA = np.arange(SECTORS) * 2 * np.pi / SECTORS


@dataclass
class Solid:
    name: str
    finish: str
    points: np.ndarray
    faces: np.ndarray
    normals: np.ndarray


def solid(name, finish, points, normals=None):
    p = np.round(np.asarray(points, float), 7)
    hull = ConvexHull(p)
    f = hull.simplices.copy()
    a, b, c = p[f].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    f[flip] = f[flip, ::-1]
    keep, remap = np.unique(f.ravel(), return_inverse=True)
    p, f = p[keep], remap.reshape(-1, 3)
    if normals is None:
        normals = trimesh.Trimesh(p, f, process=False).vertex_normals
    else:
        normals = np.asarray(normals)[keep]
    return Solid(name, finish, p, f, normals)


def join(parts):
    offsets = np.cumsum([0] + [len(s.points) for s in parts])
    return (
        np.vstack([s.points for s in parts]),
        np.vstack([s.faces + offsets[i] for i, s in enumerate(parts)]),
        np.vstack([s.normals for s in parts]),
    )


def loft(name, finish, rings):
    """Split at planar stations to keep both vertices and polygons below 64.

    The two neighbouring hulls receive exactly the same end loop. Compute
    normals on the whole skin first so the splits do not appear in the finish.
    """
    p = np.asarray(rings)
    tangent = np.roll(p, -1, axis=1) - np.roll(p, 1, axis=1)
    normals = np.cross(tangent, np.gradient(p, axis=0))
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    axis = p[-1].mean(0) - p[0].mean(0)
    axis /= np.linalg.norm(axis)
    normals[0] -= 2 * axis
    normals[-1] += 2 * axis
    normals /= np.linalg.norm(normals, axis=2, keepdims=True)
    for i in range(len(rings) - 1):
        yield solid(
            f"{name}_{i}", finish, p[i : i + 2].reshape(-1, 3), normals[i : i + 2].reshape(-1, 3)
        )


def cut(finish, length, width, power, rings, shear, seed):
    """Knife faces bounded by uneven rounded edges; shear offsets the upper cut."""
    t = np.arange(24) * np.pi / 12
    xy = np.stack((np.cos(t), np.sin(t)), axis=1)
    xy = np.sign(xy) * abs(xy) ** power * [length / 2, width / 2]
    irregularity = 0.018 if finish == "carrot" else 0.05
    xy *= 1 + irregularity * (np.sin(3 * t + seed) + 0.6 * np.cos(5 * t))[:, None]
    xy = xy[ConvexHull(xy).vertices]
    # Suppress nearly collinear vertices that the native cooker would merge.
    a, b = np.roll(xy, 1, axis=0), np.roll(xy, -1, axis=0)
    distance = abs(
        (b[:, 0] - a[:, 0]) * (xy[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (xy[:, 0] - a[:, 0])
    ) / np.linalg.norm(b - a, axis=1)
    xy = xy[distance > 0.02]
    loops = [
        np.column_stack((xy * scale + np.array(shear) * z, np.full(len(xy), z)))
        for z, scale in rings
    ]
    if finish == "beef":
        loops[-1][:, 2] += 0.065 * loops[-1][:, 0] - 0.04 * loops[-1][:, 1]
    return list(loft("cut", finish, loops))


def potato():
    # Two intersecting knife planes and a bowed, tapering strip of peel.
    section = np.array(
        [
            (-14, -11),
            (-12, -12),
            (8, -12),
            (12, -10),
            (14, -6),
            (15, 0),
            (14, 6),
            (12, 12),
            (10, 13),
            (7, 12),
            (-14, -3),
        ]
    )
    loops = []
    for x, scale in [
        (-23, 0.36),
        (-21, 0.68),
        (-14, 0.94),
        (-3, 1.04),
        (9, 1.02),
        (17, 0.88),
        (21, 0.67),
        (22, 0.46),
    ]:
        loops.append(
            [(x + 0.07 * y * scale, y * scale + 0.05 * x, (z + 4) * scale - 4) for y, z in section]
        )
    return list(loft("wedge", "potato", loops))


def mushroom():
    # A rolled cap edge and a distinct tapered stem. Leave the recesses
    # beneath the gills open all the way through the slice.
    t = np.linspace(0, np.pi, 19)
    cap = np.column_stack((21.6 * np.cos(t), -1 + 17.5 * np.sin(t) ** 0.83 + 0.8 * np.sin(4 * t)))
    cap = np.vstack(
        (cap, [(-20, -3.5), (-14, -5.0), (-6.2, -5.65), (6.2, -5.65), (15, -4.85), (20.5, -3.4)])
    )
    stem = np.array(
        [
            [-5.1, -5.65],
            [-4.8, -14.2],
            [-4, -16.6],
            [-2, -17.9],
            [3, -17.7],
            [5.6, -16.8],
            [6.5, -15.1],
            [5.5, -5.65],
        ]
    )
    for name, outline in [("cap", cap), ("stem", stem)]:
        loops = [
            [(x * s, (y + 5.65) * s - 5.65, z) for x, y in outline]
            for z, s in [(-5.6, 0.93), (-4.6, 1), (3.8, 0.996), (5.6, 0.93)]
        ]
        yield from loft(name, "shiitake", loops)


def profile(wok):
    """Inside and outside of the pressed shell, along the same wall normals."""
    angle = np.linspace(0, np.deg2rad(77), 12 if wok else 10)
    r, z, a, b, thickness = (55, 2.3, 82, 82, 2.3) if wok else (34, 9, 50, 70, 4.2)
    for t in angle:
        inner = np.array([r + a * np.sin(t), z + b * (1 - np.cos(t))])
        normal = np.array([-b * np.sin(t), a * np.cos(t)])
        normal /= np.linalg.norm(normal)
        yield inner, inner - thickness * normal, normal


def radial(t, rz):
    r, z = rz
    return (r * np.cos(t), r * np.sin(t), z)


def band(label, finish, section, normals):
    for i, (t, u) in enumerate(pairwise([*THETA, THETA[0]])):
        yield solid(
            f"{label}_{i:02}",
            finish,
            [radial(a, p) for a in (t, u) for p in section],
            [radial(a, n) for a in (t, u) for n in normals],
        )


def vessel(wok):
    finish = "seasoned" if wok else "porcelain"
    rows = list(profile(wok))
    inner, outer, _ = rows[0]
    quarter = SECTORS // 4
    for i in range(4):
        arc = THETA[np.arange(i * quarter, (i + 1) * quarter + 1) % SECTORS]
        rings = [[(0, 0, p[1])] + [radial(t, p) for t in arc] for p in (inner, outer)]
        yield solid(
            f"floor_{i}",
            finish,
            np.vstack(rings),
            [(0, 0, 1)] * (quarter + 2) + [(0, 0, -1)] * (quarter + 2),
        )
    for i, ((a, b, n), (c, d, m)) in enumerate(pairwise(rows)):
        yield from band(f"wall_{i:02}", finish, [a, b, c, d], [n, -n, m, -m])
    # Turn the rim through a half-circle in the last wall's tangent plane.
    inner, outer, n = rows[-1]
    along = np.array([n[1], -n[0]])
    normals = [np.cos(t) * n + np.sin(t) * along for t in np.linspace(0, np.pi, 6)]
    rim = [(inner + outer) / 2 + np.linalg.norm(inner - outer) * 0.5 * v for v in normals]
    yield from band("rim", "steel" if wok else finish, rim, normals)
    if not wok:
        yield from band(
            "foot",
            finish,
            [(28, 4.8), (28, 1), (29, 0), (33, 0), (34, 1), (34, 4.8)],
            [(-1, 0), (-1, 0), (0, -1), (0, -1), (1, 0), (1, 0)],
        )


def turned(name, finish, profile, angle=0, origin=(0, 0, 0), sides=24):
    """Lathe sections along +X. Each station gives x, radius and vertical radius."""
    rot = Rotation.from_euler("y", -angle, degrees=True)
    points, normals = [], []
    for i, (x, w, h) in enumerate(profile):
        for t in np.arange(sides) * 2 * np.pi / sides:
            points.append((x, w * np.cos(t), h * np.sin(t)))
            lo, hi = profile[max(i - 1, 0)], profile[min(i + 1, len(profile) - 1)]
            slope = (hi[1] - lo[1]) / (hi[0] - lo[0])
            normals.append((-slope, np.cos(t), w / h * np.sin(t)))
    normals = np.array(normals) / np.linalg.norm(normals, axis=1)[:, None]
    points = rot.apply(points) + origin
    normals = rot.apply(normals)
    for i in range(len(profile) - 1):
        span = slice(i * sides, (i + 2) * sides)
        yield solid(f"{name}_{i}", finish, points[span], normals[span])


def grip(origin, angle, scale):
    # Short ferrule, turned hardwood palm swell, brass joint and rounded butt.
    stations = [
        ("ferrule", "steel", [(0, 7), (3, 8.4), (14, 9.3)]),
        ("ferrule_ring", "brass", [(14, 9.3), (17, 9.3)]),
        ("fore", "walnut", [(17, 9.3), (21, 9.6), (34, 9.2)]),
        ("palm", "walnut", [(34, 9.2), (68, 10), (89, 9.9), (113, 9.25)]),
        ("heel", "walnut", [(113, 9.25), (127, 10), (133, 9.8)]),
        ("heel_ring", "brass", [(133, 9.8), (135, 9.8)]),
        ("butt", "walnut", [(135, 9.8), (138, 9.5), (140, 8), (141, 5)]),
    ]
    for name, finish, rings in stations:
        yield from turned(
            name, finish, [(x, r * scale, r * 0.98 * scale) for x, r in rings], angle, origin
        )


def wok():
    yield from vessel(True)
    # Use the supporting plane at the mounting height. A curved seat
    # convexified across its width would cut through the cooking surface.
    rings = np.array([inside for inside, _, _ in profile(True)])
    band = np.searchsorted(rings[:, 1], 52)
    (r1, z1), (r2, z2) = rings[band - 1 : band + 1]
    for part in turned(
        "socket", "steel", [(0, 17, 5.8), (8, 15, 6.7), (21, 8, 6)], 14, (131, 0, 52), sides=16
    ):
        if part.name == "socket_0":
            x, _, z = part.points[:16].T
            x[:] = r1 + (z - z1) * (r2 - r1) / (z2 - z1) + 0.5
            part = solid(part.name, part.finish, part.points, part.normals)
        yield part
    yield from grip((151, 0, 57), 10, 1.22)


def spatula():
    # Pressed blade. Stations are (setback, half-width, underside, gauge, wing lift).
    stations = [
        (0, 34, 0, 0.48, 1.4),
        (6, 39, 0, 1.32, 2.2),
        (43, 40, 0, 1.32, 4.2),
        (65, 36, 1.8, 1.32, 5),
        (80, 26, 6.3, 1.5, 3.6),
        (90, 10, 13, 2.2, 0.6),
    ]

    def point(row, u, top):
        x, w, z, gauge, rise = row
        return (
            x + (5 if x < 10 else -3 if x > 60 else 0) * u * u,
            w * u,
            z + rise * u * u + top * gauge,
        )

    def normal(k, u, top):
        a, b = stations[max(0, k - 1)], stations[min(k + 1, len(stations) - 1)]
        row = stations[k]
        across = np.subtract(point(row, u + 0.01, top), point(row, u - 0.01, top))
        along = np.subtract(point(b, u, top), point(a, u, top))
        n = np.cross(along, across)
        return n * ((2 * top - 1) / np.linalg.norm(n))

    for i, rows in enumerate(pairwise(stations)):
        for j, span in enumerate(pairwise(np.linspace(-1, 1, 9))):
            yield solid(
                f"blade_{i}_{j}",
                "steel",
                [point(row, u, top) for row in rows for u in span for top in (0, 1)],
                [normal(k, u, top) for k in (i, i + 1) for u in span for top in (0, 1)],
            )
    # Forged offset neck clears the lip when the blade is low in the wok.
    neck = [(89, 14, 9, 1.1), (101, 24, 6.5, 1.5), (131, 52, 5, 2.3), (156, 64, 6.8, 3.5)]
    yield from loft(
        "shank",
        "steel",
        [
            [(x, w * np.cos(t), z + h * np.sin(t)) for t in np.arange(16) * np.pi / 8]
            for x, z, w, h in neck
        ],
    )
    yield from grip((155, 0, 64), 11, 1)


def food_pose(parts, x, y, yaw, tilt=0):
    rot = Rotation.from_euler("ZX", (yaw, tilt), degrees=True)
    points = rot.apply(join(parts)[0]) + [x, y, 0]
    # Support function of the polygonal cooking surface, including every facet.
    angles = THETA + np.pi / SECTORS
    radial = points[:, :2] @ np.array([np.cos(angles), np.sin(angles)])
    radius = radial.max(axis=1) / np.cos(np.pi / SECTORS)
    rings = np.array([inside for inside, _, _ in profile(True)])
    height = np.interp(radius, *rings.T)
    return PAN + [x, y, (height - points[:, 2]).max() + 0.6], rot


def objects():
    yield "cooking_pot", list(wok()), None, PAN, Rotation.from_euler("z", 197, degrees=True)
    beef = cut(
        "beef",
        34,
        28,
        0.48,
        [(-12, 0.71), (-10, 0.92), (-6, 1), (5, 0.98), (10, 0.86), (12, 0.64)],
        (0.09, -0.04),
        3,
    )
    pork = cut(
        "pork",
        39,
        21,
        0.38,
        [(-10, 0.78), (-8, 0.97), (4, 1), (8, 0.94), (10, 0.76)],
        (-0.06, 0.09),
        17,
    )
    carrot = cut(
        "carrot", 35, 30, 1, [(-7, 0.89), (-5.5, 1), (5.5, 0.99), (7, 0.91)], (0.27, 0.03), 5
    )
    for name, parts, grams, pose in [
        ("meat_chunk_0", beef, 22, (-26, -19, -18)),
        ("meat_chunk_1", pork, 16, (19, -21, 19)),
        ("potato_chunk_0", potato(), 24, (-21, 20, 8)),
        ("carrot_slice", carrot, 13, (25, 17, -37)),
        ("mushroom_slice", list(mushroom()), 11, (0, 76, 0, 15)),
    ]:
        yield name, parts, grams, *food_pose(parts, *pose)
    yield "empty_bowl", list(vessel(False)), None, (204, 503, TABLE + 0.35), Rotation.identity()
    tool = list(spatula())
    # Rest the blade heel and handle butt on their common support plane.
    xyz = join(tool)[0]

    def heights(angle):
        return Rotation.from_euler("y", angle).apply(xyz)[:, 2]

    angle = brentq(
        lambda a: heights(a)[xyz[:, 0] < 100].min() - heights(a)[xyz[:, 0] > 200].min(), 0, 0.7
    )
    offset = (3, 283, TABLE + 0.35 - heights(angle).min())
    yield "spatula", tool, None, offset, Rotation.from_euler("ZY", [np.deg2rad(-10), angle])


def mass_properties(parts, grams):
    """Integrate each material, then shift its inertia to the assembly centroid."""
    props = []
    for finish in sorted({s.finish for s in parts}):
        p, f, _ = join([s for s in parts if s.finish == finish])
        props.append(
            trimesh.triangles.mass_properties(p[f] * 0.001, density=DENSITY.get(finish, 1000))
        )
    mass = sum(q.mass for q in props)
    center = sum(q.center_mass * q.mass for q in props) / mass
    inertia = np.zeros((3, 3))
    for q in props:
        d = q.center_mass - center
        inertia += q.inertia + q.mass * (np.eye(3) * (d @ d) - np.outer(d, d))
    if grams is not None:
        inertia *= grams * 0.001 / mass
        mass = grams * 0.001
    moments, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return mass, center, moments, Rotation.from_matrix(axes)


def stage():
    s = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(s, "Z")
    UsdGeom.SetStageMetersPerUnit(s, 1)
    UsdPhysics.SetStageKilogramsPerUnit(s, 1)
    return s


def quaternion(rot):
    x, y, z, w = rot.as_quat()
    return Gf.Quatf(w, x, y, z)


def physx(prim, api, name, value):
    prim.AddAppliedSchema("Physx" + api + "API")
    dtype = {
        float: Sdf.ValueTypeNames.Float,
        bool: Sdf.ValueTypeNames.Bool,
        int: Sdf.ValueTypeNames.Int,
    }[type(value)]
    prim.CreateAttribute(f"physx{api}:{name}", dtype, custom=False).Set(value)


def mesh(s, path, p, f):
    m = UsdGeom.Mesh.Define(s, path)
    # Cook in mm so the absolute plane tolerance preserves the knife bevels.
    # Both stages convert to metres at the same mesh transform.
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.astype("f")))
    m.AddScaleOp().Set(Gf.Vec3f(0.001))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(f)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.flatten().astype("i")))
    m.CreateSubdivisionSchemeAttr("none")
    return m


def rigid(body, parts, grams):
    rb = UsdPhysics.RigidBodyAPI.Apply(body)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(False)
    physx(body, "RigidBody", "disableGravity", False)
    physx(body, "RigidBody", "sleepThreshold", 0.0)
    physx(body, "ContactReport", "threshold", 0.0)
    mass, center, inertia, axes = mass_properties(parts, grams)
    api = UsdPhysics.MassAPI.Apply(body)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    api.CreatePrincipalAxesAttr(quaternion(axes))


def offsets(prim):
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)


def physics(items):
    s = stage()
    table = s.DefinePrim("/Table")
    table.GetReferences().AddReference(str(ROOT / "models/stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    for child in table.GetChildren():
        if child.HasAPI(UsdPhysics.CollisionAPI):
            offsets(child)
    materials = {}
    for name, (static, dynamic) in FRICTION.items():
        mat = UsdShade.Material.Define(s, "/KitchenMaterials/" + name)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0)
        materials[name] = mat
    for name, parts, grams, pos, rot in items:
        xform = UsdGeom.Xform.Define(s, "/" + name)
        xform.AddTranslateOp().Set(Gf.Vec3d(*pos) * 0.001)
        xform.AddOrientOp().Set(quaternion(rot))
        rigid(xform.GetPrim(), parts, grams)
        for part in parts:
            p = mesh(s, f"/{name}/{part.name}", part.points, part.faces).GetPrim()
            UsdPhysics.CollisionAPI.Apply(p).CreateCollisionEnabledAttr(True)
            UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
            physx(p, "ConvexHullCollision", "hullVertexLimit", 64)
            physx(p, "ConvexHullCollision", "minThickness", 0.0001)
            offsets(p)
            UsdShade.MaterialBindingAPI.Apply(p).Bind(
                materials[part.finish], materialPurpose="physics"
            )
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(s.GetRootLayer())
    out.GetPrimAtPath("/Table").referenceList.explicitItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    out.Export(str(ROOT / "models/kitchen_physics.usdc"))


def mix(a, b, weight):
    w = np.clip(weight, 0, 1)[..., None]
    return (1 - w) * np.asarray(a) + w * np.asarray(b)


def texture(name):
    """Bake colour and roughness (alpha); food relief is tangent-space, never displacement."""
    rng = np.random.default_rng(170 + list(FRICTION).index(name))
    v, u = np.mgrid[0:1:512j, 0:1:512j]
    x, y = (u - 0.5) * 52, (v - 0.6) * 52

    def noise(sigma):
        field = gaussian_filter(rng.standard_normal(u.shape), sigma, mode="wrap")
        return field / field.std()

    fine, grain, pores, patch, cloud = [noise(s) for s in (0, 0.85, 2.6, 9, 26)]
    texture = 0.46 * patch + 0.3 * pores + 0.18 * grain + 0.06 * fine
    if name in ("beef", "pork"):
        # Fibres, caramelised blisters and exposed fat on the knife face.
        fibre = noise((0.85, 11)) + 0.6 * noise((2, 28))
        char = np.clip(0.85 * texture + 0.34 * cloud + 0.21 * fibre - 0.47, 0, 1)
        layer = y + 1.3 * np.sin(x * 0.25) + 0.4 * patch + 0.3 * pores + 0.12 * fibre
        if name == "pork":
            fat = np.maximum(1.4 - abs(layer + 4.8) * 0.65, 1.45 - abs(layer - 2) * 0.42)
            rgb = mix((167, 72, 43), (239, 182, 112), fat)
        else:
            fat = 0.6 - 4 * abs(np.sin(layer * 0.36 + cloud) * 1.25) - 0.45 * texture
            rgb = mix((130, 55, 31), (208, 122, 66), fat)
        rgb = (
            mix(rgb, (55, 22, 13), char)
            + (11 * fibre + 9 * grain + 7 * cloud + 6 * fine)[..., None]
        )
        height = 0.19 * grain + 0.4 * pores + 0.29 * fibre + 0.38 * patch - 0.36 * char
        rough = 0.295 + 0.057 * grain + 0.08 * texture
    elif name == "potato":
        edge = np.hypot(x / 24, y / 15)
        roast = np.clip(0.24 * texture + 0.22 * cloud + 0.79 * edge**4, 0, 1)
        flesh = mix((255, 224, 152), (207, 129, 47), roast)
        skin = mix((188, 110, 42), (93, 43, 15), texture * 0.45 + 0.2)
        brown = (y + 1.7 * (x / 19) ** 2 + 0.42 * patch - 8.6) * 0.65
        rgb = (
            mix(flesh, skin, np.maximum(brown, v < 0.2))
            + (grain * 6 + fine * 5 + pores * 4)[..., None]
        )
        rgb = mix(rgb, (76, 38, 17), (grain + pores - 3.1) * 0.65)
        height = 0.09 * grain + 0.16 * pores + 0.11 * fine + 0.21 * patch
        rough = 0.41 + 0.06 * texture
    elif name == "carrot":
        r = np.hypot(x / 17.5, y / 15) + 0.014 * patch + 0.004 * pores
        theta = np.arctan2(y / 15, x / 17.5)
        rays = np.sin(60 * theta + 0.8 * cloud + 0.2 * patch)
        ring = np.cos(96 * r + 0.6 * rays) + 1.7 * np.cos(34 * r + 0.2 * cloud)
        core = np.clip(15 * (0.46 - r) + 0.46 * rays, 0, 1)
        rgb = mix((244, 92, 12), (255, 154, 37), core)
        rgb = mix(rgb, (255, 188, 60), np.exp(-(((r - 0.46) / 0.027) ** 2)) * 0.7)
        rgb = mix(rgb, (195, 60, 6), 0.42 * (v < 0.2) + 0.33 * (r > 0.93))
        rgb += (3.4 * ring + 4 * rays + 5 * texture + 3 * grain)[..., None]
        height = 0.07 * grain + 0.09 * pores + 0.06 * ring + 0.06 * rays
        rough = 0.34 + 0.045 * texture
    elif name == "shiitake":
        r = np.hypot(x / 21.6, (y + 2) / 18) + 0.014 * patch
        cap = np.clip((r - 0.78) * 10 + 0.12 * pores, 0, 1)
        gills = np.sin(69 * np.arctan2(x, y + 18) + 0.24 * patch)
        stripe = np.clip(1 - abs(y + 3 - 0.08 * abs(x)) * 0.28, 0, 1) * np.clip(
            (abs(x) - 4.8) / 2, 0, 1
        )
        stem = noise((14, 1.2))
        rgb = mix((248, 223, 180), (111, 53, 24), cap)
        rgb = mix(rgb, (90, 44, 22), stripe * (0.63 + 0.27 * gills))
        rgb = mix(rgb, (226, 198, 149), np.clip((-y - 4) * 0.28, 0, 1) * (abs(x) < 7))
        rgb = mix(rgb, (102, 51, 26), v < 0.2)
        rgb += (5 * grain + 9 * texture + 5 * stem + 5 * pores)[..., None]
        height = 0.1 * grain + 0.16 * pores + 0.15 * stem + 0.55 * stripe * gills
        rough = 0.4 + 0.045 * texture
    elif name == "walnut":
        grain_line = v * 124 + 2 * np.sin(u * 7 + v * 9) + 0.45 * cloud + 0.13 * patch
        wood = 0.26 * np.sin(2 * np.pi * grain_line) + 0.36 * noise((1, 36)) + 0.12 * noise((3, 65))
        rgb = mix((67, 26, 13), (193, 105, 48), 0.53 + 0.52 * wood + 0.1 * cloud)
        rgb += (4 * grain + 3 * fine)[..., None]
        rough = 0.38 + 0.05 * wood
    elif name == "seasoned":
        spun = np.sin(2 * np.pi * 206 * np.hypot(u - 0.5, v - 0.5) + 0.7 * grain)
        rgb = mix((39, 45, 51), (78, 80, 79), 0.47 + 0.12 * cloud + 0.09 * texture)
        rgb += (4 * spun + 4 * grain + 3 * fine)[..., None]
        rough = 0.355 + 0.032 * cloud + 0.044 * texture + 0.03 * spun
    elif name == "porcelain":
        # Underglaze cobalt lines above the foot and just below the rolled edge.
        z = v * 70 + 0.048 * patch
        ink = (abs(z - 58) < 1.2) | (abs(z - 54) < 0.35) | (z > 63.6) | (abs(z - 8.1) < 0.48)
        rgb = mix((231, 238, 227), (24, 67, 99), ink)
        rgb = mix(rgb, (74, 92, 83), np.clip(grain - 2.85, 0, 1))
        rgb += (2 * cloud + 1.8 * grain)[..., None]
        rough = 0.21 + 0.018 * texture
    else:
        brush = noise((0.36, 12))
        base = (226, 171, 83) if name == "brass" else (191, 199, 205)
        rgb = base + (6 * brush + 2 * grain + 3 * fine)[..., None]
        rough = 0.29 + 0.04 * brush + 0.024 * cloud
    path = ROOT / "textures" / f"kitchen_{name}.png"
    packed = np.dstack((rgb, 255 * rough))
    Image.fromarray(np.clip(packed[::-1], 0, 255).astype("uint8")).save(path)
    if name in FOOD:
        dy, dx = np.gradient(height)
        n = np.dstack((-dx, -dy, np.ones_like(dx)))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        relief = path.with_name(f"kitchen_{name}_normal.png")
        Image.fromarray(((n[::-1] + 1) * 127.5).astype("uint8")).save(relief)


def coordinates(name, body, points, faces):
    """Face-varying chart for the cut faces and their skin or transverse grain."""
    tri = points[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    x, y, z = tri.transpose(2, 0, 1)
    if name == "seasoned":
        return np.stack((0.5 + x / 280, 0.5 + y / 280), axis=2)
    if name == "porcelain":
        return np.stack((0.5 + np.arctan2(y, x) / (2 * np.pi), z / 70), axis=2)
    if name == "walnut":
        base, rise, angle = (151, 57, 10) if body == "cooking_pot" else (155, 64, 11)
        h = z - rise - (x - base) * np.tan(np.deg2rad(angle))
        v = 0.5 + np.arctan2(h, y) / (2 * np.pi)
        v = np.where((np.ptp(v, axis=1) > 0.5)[:, None] & (v < 0.5), v + 1, v)
        return np.stack(((x - base) / 150, v), axis=2)
    if name in ("steel", "brass"):
        return np.stack((x / 150, (y + 0.5 * z) / 90), axis=2)
    u, v = 0.5 + x / 52, 0.6 + y / 52
    if name == "pork":
        u = np.where((abs(normal[:, 0]) > 0.7)[:, None], 0.5 + z / 52, u)
        v += 0.28 * z / 52
    elif name == "beef":
        side = np.argmax(abs(normal), axis=1)[:, None]
        u = np.where(side == 0, 0.5 + z / 52, u)
        v = np.where(side == 1, 0.6 + z / 52, v)
    elif name == "potato":
        peel = (normal[:, 1] > 0.42)[:, None]
        u = np.where((abs(normal[:, 0]) > 0.65)[:, None], 0.5 + z / 52, u)
        v = np.where(peel, 0.10 + z / 155, v)
    elif name == "carrot":
        u = 0.5 + (x - 0.27 * z) / 52
        v = np.where((abs(normal[:, 2]) < 0.52)[:, None], 0.1 + z / 86, v)
    else:
        skin = (abs(normal[:, 2]) < 0.54)[:, None] & (y.mean(1) > -3)[:, None]
        v = np.where(skin, 0.10 + z / 75, v)
    return np.stack((u, v), axis=2)


def surface(s, name):
    texture(name)
    path = "/World/KitchenLooks/" + name
    mat = UsdShade.Material.Define(s, path)
    types = Sdf.ValueTypeNames
    shader = UsdShade.Shader.Define(s, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    metal = {"steel": 0.85, "brass": 0.85, "seasoned": 0.55}.get(name, 0)
    shader.CreateInput("metallic", types.Float).Set(metal)
    uv = UsdShade.Shader.Define(s, path + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", types.String).Set("st")
    uv.CreateOutput("result", types.Float2)

    def sampler(suffix):
        tex = UsdShade.Shader.Define(s, path + ("/Normal" if suffix else "/Colour"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", types.Asset).Set(
            Sdf.AssetPath(f"../textures/kitchen_{name}{suffix}.png")
        )
        tex.CreateInput("sourceColorSpace", types.Token).Set("raw" if suffix else "sRGB")
        tex.CreateInput("wrapS", types.Token).Set("repeat")
        tex.CreateInput("wrapT", types.Token).Set("repeat")
        tex.CreateInput("st", types.Float2).ConnectToSource(uv.GetOutput("result"))
        tex.CreateOutput("rgb", types.Float3)
        return tex

    color = sampler("")
    shader.CreateInput("diffuseColor", types.Color3f).ConnectToSource(color.GetOutput("rgb"))
    shader.CreateInput("roughness", types.Float).ConnectToSource(
        color.CreateOutput("a", types.Float)
    )
    if name in FOOD:
        bump = sampler("_normal")
        bump.CreateInput("scale", types.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
        bump.CreateInput("bias", types.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        shader.CreateInput("normal", types.Normal3f).ConnectToSource(bump.GetOutput("rgb"))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def visual(items):
    s = stage()
    s.SetDefaultPrim(UsdGeom.Xform.Define(s, "/World").GetPrim())
    UsdGeom.Xform.Define(s, "/World/Objects")
    materials = {name: surface(s, name) for name in FRICTION}
    for name, parts, _, pos, rot in items:
        path = "/World/Objects/" + name
        xform = UsdGeom.Xform.Define(s, path)
        xform.AddTranslateOp().Set(Gf.Vec3d(*pos) * 0.001)
        xform.AddOrientOp().Set(quaternion(rot))
        xform.AddScaleOp().Set(Gf.Vec3f(1))
        for finish in sorted({q.finish for q in parts}):
            p, f, n = join([q for q in parts if q.finish == finish])
            shape = mesh(s, path + "/" + finish, p, f)
            shape.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype("f")))
            shape.SetNormalsInterpolation("vertex")
            st = UsdGeom.PrimvarsAPI(shape).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            )
            uv = coordinates(finish, name, p, f)
            st.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2).astype("f")))
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(materials[finish])
    s.GetRootLayer().Export(str(ROOT / "models/kitchen.usdc"))


if __name__ == "__main__":
    items = list(objects())
    physics(items)
    visual(items)
