"""Build the pour-over kettle and loose indexed lid. Dimensions below are mm.

Run with usd-core, numpy, scipy and trimesh. The physics layer references the
display model and applies convex collision directly to each closed solid.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import trimesh
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"
NAME = "lift_kettle_lid"
ORIGIN = np.array([13.608, 602.6558, 822.5])
SEAT = 147
MOUTH = 43
SKIRT = 40.7
N = 64
STEP = 2 * np.pi / N

# Linear base colour, metallic, roughness and bulk density (kg/m³).
FINISHES = {
    "Graphite": ((0.045, 0.057, 0.065), 0.42, 0.36, 7850),
    "Steel": ((0.52, 0.54, 0.56), 0.94, 0.29, 7850),
    "Polished": ((0.65, 0.66, 0.67), 0.98, 0.19, 7850),
    "Brass": ((0.76, 0.38, 0.115), 0.84, 0.25, 8500),
    "Silicone": ((0.018, 0.021, 0.023), 0.0, 0.52, 1100),
}
FRICTION = {"Metal": (0.28, 0.22), "Grip": (0.95, 0.85)}


def radial(r, z, angle):
    return r * np.cos(angle), r * np.sin(angle), z


def band(name, finish, section, omit=()):
    """Revolve a convex radial section without bridging the bore."""
    for i in range(N):
        if i not in omit:
            points = [radial(r, z, j * STEP) for j in (i, i + 1) for r, z in section]
            yield f"{name}_{i:02}", finish, points


def disk(name, finish, r0, z0, r1, z1):
    # Quarter the large discs to stay below the native 64-vertex hull budget.
    for i in range(4):
        arc = np.arange(N // 4 + 1) * STEP + i * np.pi / 2
        points = []
        for r, z in [(r0, z0), (r1, z1)]:
            points.extend([(0, 0, z), *(radial(r, z, a) for a in arc)])
        yield f"{name}_{i}", finish, points


def pierced(name, finish, point, half_width, half_height, radius):
    """Replace a two-sector panel by 16 solids surrounding a through-hole.

    The midpoint on either long edge preserves the bend between the two
    sectors. Both sides use the same angular samples and meet at the bore.
    """
    rings = []
    for angle in np.arange(17) * np.pi / 8:
        v = np.array([np.cos(angle), np.sin(angle)])
        border = v / np.max(abs(v))
        hole = radius * v / [half_width, half_height]
        rings.append([point(u, w, side) for u, w in (border, hole) for side in (0, 1)])
    for i, (a, b) in enumerate(pairwise(rings)):
        yield f"{name}_{i:02}", finish, a + b


def vessel():
    yield from disk("Pad", "Silicone", 59.5, 0, 61, 2)
    yield from disk("Sole", "Steel", 63, 2, 66, 3.15)
    yield from band("Heel", "Polished", [(65, 3.15), (66, 3.15), (67.4, 5.5), (66.4, 5.5)])
    # Pressed steel wall. The two panels on the spout axis have an open port.
    wall = [
        (66.4, 5.5, 67.4),
        (69.1, 15, 70),
        (69.1, 24, 70),
        (69.1, 39, 70),
        (69.1, 45, 70),
        (67, 68, 67.9),
        (57.1, 111, 58),
        (50.1, 132, 51),
        (49.1, 137, 50),
        (49.1, 143, 50),
    ]
    for j, ((ri, z, ro), (ti, h, to)) in enumerate(pairwise(wall)):
        section = [(ri, z), (ro, z), (to, h), (ti, h)]
        omit = (N // 2 - 1, N // 2) if z == 24 else ()
        yield from band(f"Shell_{j}", "Graphite", section, omit)

    def port(u, w, side):
        r = 69.1 + 0.9 * side
        return -r * (1 - abs(u) * (1 - np.cos(STEP))), r * u * np.sin(STEP), 31.5 + w * 7.5

    yield from pierced("Inlet", "Graphite", port, 70 * np.sin(STEP), 7.5, 6.1)
    # The two gold sectors have a deeper radial cut for the single lid key.
    # A continuous outer land still supports the flange across this cut.
    for i in range(N):
        index = i in (0, N - 1)
        r = 47.4 if index else MOUTH
        section = [(r, 143), (50, 143), (51.3, 144.4), (51.3, 146.5), (50.8, SEAT), (r, SEAT)]
        points = [radial(x, z, j * STEP) for j in (i, i + 1) for x, z in section]
        yield f"Rim_{i:02}", "Brass" if index else "Steel", points


def sweep(name, stations, sides, hollow=False):
    """Section planes normal to the centreline of the bent spout or grip."""
    path = np.array([s[:2] for s in stations], float)
    tangent = np.gradient(path, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    t = np.arange(sides) * (2 * np.pi / sides)
    prev = None
    for i, ((x, z, a, b, finish), (dx, dz)) in enumerate(zip(stations, tangent)):
        center = np.array([x, 0, z])
        # The grip section is a rounded oval. The tube keeps an open lumen.
        cross = np.stack((dz * np.cos(t), np.sin(t), -dx * np.cos(t)), axis=1)
        if hollow:
            ring = np.stack([center + r * cross for r in (a, b)], axis=1)
        else:
            oval = np.stack((a * np.cos(t), b * np.sin(t)), axis=1)
            oval /= np.linalg.norm(np.stack((np.cos(t), np.sin(t)), axis=1), 2.5, axis=1)[:, None]
            ring = center + np.stack((dz * oval[:, 0], oval[:, 1], -dx * oval[:, 0]), axis=1)
        if prev is not None:
            if hollow:
                for j in range(sides):
                    ids = [j, (j + 1) % sides]
                    yield (
                        f"{name}_{i:02}_{j:02}",
                        finish,
                        np.vstack([prev[ids], ring[ids]]).reshape(-1, 3),
                    )
            else:
                # Split at the mould parting plane. A single bent oval can
                # lose vertices when PhysX merges nearly coplanar facets.
                for side in range(2):
                    ids = (np.arange(sides // 2 + 1) + side * (sides // 2)) % sides
                    yield f"{name}_{i:02}_{side}", finish, np.vstack([prev[ids], ring[ids]])
        prev = ring


def kettle():
    yield from vessel()
    # x, z, outer radius, inner radius, finish of the preceding span.
    spout = [
        (-69.4, 31.5, 10.2, 6.1, None),
        (-72, 31.5, 10.2, 6.1, "Steel"),
        (-74, 31.5, 8.6, 6.1, "Polished"),
        (-77, 31.5, 7.8, 6.8, "Graphite"),
        (-84, 31.7, 7.7, 6.8, "Graphite"),
        (-91, 33, 7.6, 6.7, "Graphite"),
        (-97, 36, 7.5, 6.6, "Graphite"),
        (-102, 41, 7.4, 6.5, "Graphite"),
        (-106, 48, 7.3, 6.4, "Graphite"),
        (-109, 57, 7.2, 6.3, "Graphite"),
        (-111, 69, 7.1, 6.2, "Graphite"),
        (-112.5, 83, 7, 6.1, "Graphite"),
        (-114, 97, 6.9, 6.0, "Graphite"),
        (-116.5, 111, 6.8, 5.9, "Graphite"),
        (-120, 122, 6.7, 5.8, "Graphite"),
        (-125, 131, 6.6, 5.7, "Graphite"),
        (-131.5, 138, 6.5, 5.6, "Graphite"),
        (-140, 143, 6.4, 5.5, "Graphite"),
        (-148, 145.8, 6.3, 5.4, "Graphite"),
        (-155, 147, 6.2, 5.3, "Graphite"),
        (-158, 147.4, 6.3, 5.3, "Steel"),
        (-159.8, 147.65, 6, 5.3, "Polished"),
    ]
    yield from sweep("Spout", spout, 16, hollow=True)
    # Two ferrules join the continuous insulated bow to the shell.
    grip = [
        (69, 32, 8.2, 11, None),
        (73, 32, 8.2, 11, "Steel"),
        (76, 32, 7.6, 10, "Brass"),
        (84, 32, 7.3, 10, "Silicone"),
        (92, 32.7, 7.1, 10, "Silicone"),
        (100, 35, 7.3, 10.1, "Silicone"),
        (106, 39, 7.6, 10.3, "Silicone"),
        (110, 45, 8.3, 10.7, "Silicone"),
        (112.3, 53, 9.2, 11.2, "Silicone"),
        (113.7, 65, 9.8, 11.4, "Silicone"),
        (115, 82, 10.3, 11.8, "Silicone"),
        (116, 100, 10.5, 12, "Silicone"),
        (115.6, 112, 10.2, 12, "Silicone"),
        (113, 121, 9.5, 11.8, "Silicone"),
        (108, 127, 8.5, 11.4, "Silicone"),
        (101, 130, 7.9, 11.1, "Silicone"),
        (92, 130.7, 7.6, 11, "Silicone"),
        (82, 129.4, 7.2, 10.8, "Silicone"),
        (69, 125.7, 6.9, 10, "Silicone"),
        (61, 123.2, 7.2, 10, "Silicone"),
        (58, 122.2, 8, 11, "Brass"),
        (53, 120.55, 8, 11, "Steel"),
    ]
    yield from sweep("Handle", grip, 24)


def lid():
    # Local Z=0 is the underside of the flange. The turned-in bottom
    # edge of the skirt is also the support surface on the counter.
    yield from band(
        "Skirt",
        "Steel",
        [
            (39.7, 0),
            (39.7, -9.7),
            (40, -10),
            (40.4, -10),
            (SKIRT, -9.7),
            (SKIRT, 0),
        ],
    )
    yield from band(
        "Flange",
        "Polished",
        [
            (SKIRT, 0),
            (48.4, 0),
            (48.8, 0.4),
            (48.8, 1.15),
            (48.35, 1.6),
            (SKIRT, 1.6),
        ],
    )
    # A short tongue under the brass pointer. No constraint resists lifting.
    yield (
        "Key",
        "Brass",
        [
            radial(r, z, a)
            for a in np.deg2rad([-3.1, 3.1])
            for r, z in [(SKIRT, 0), (45.9, 0), (45.9, -5), (45.4, -5.5), (SKIRT, -5.5)]
        ],
    )
    yield (
        "Pointer",
        "Brass",
        [(x, y, z) for z in (1.6, 1.96) for x, y in [(41, -2.5), (48, 0), (41, 2.5)]],
    )
    yield from band("Bevel", "Graphite", [(35, 3.5), (SKIRT, 0), (SKIRT, 1.6), (35, 4.85)])
    # Three steam vents pierce the sloping dome on the handle side.
    yield from band(
        "Dome",
        "Graphite",
        [(28, 6), (35, 3.5), (35, 4.85), (28, 7.35)],
        omit=(N - 3, N - 2, N - 1, 0, 1, 2),
    )
    for j in (-2, 0, 2):

        def panel(u, w, side, sector=j):
            r = 31.5 + 3.5 * w
            z = 4.75 - 1.25 * w + 1.35 * side
            middle = np.array(radial(r, z, sector * STEP))
            edge = np.array(radial(r, z, (sector + np.sign(u)) * STEP))
            return middle + abs(u) * (edge - middle)

        yield from pierced(f"Vent_{j + 2}", "Graphite", panel, 31.5 * np.sin(STEP), 3.5, 1.65)
    yield from band("Crown", "Graphite", [(12, 8), (28, 6), (28, 7.35), (12, 9.35)])
    yield from disk("Boss", "Graphite", 12, 8, 12, 9.35)
    yield from disk("Collar", "Brass", 11, 9.35, 10, 10.55)
    yield from disk("Fastener", "Polished", 5, 6.8, 6, 8)
    # Insulated mushroom knob. The undercut just above the neck gives
    # opposing fingertips a purchase without a sharp overhanging edge.
    profile = [
        (9.4, 10.55),
        (8.3, 12.3),
        (8, 16.2),
        (8.5, 18.4),
        (11.6, 21.2),
        (12.5, 23),
        (12.5, 28.6),
        (12, 30),
        (10.8, 31),
        (7.6, 31.55),
    ]
    for i, (a, b) in enumerate(pairwise(profile)):
        yield from disk(f"Knob_{i:02}", "Silicone", *a, *b)


def hull(points):
    p = np.unique(np.round(points, 8), axis=0)
    h = ConvexHull(p)
    f = h.simplices.copy()
    a, b, c = p[f].transpose(1, 0, 2)
    flip = np.sum(np.cross(b - a, c - a) * h.equations[:, :3], axis=1) < 0
    f[flip] = f[flip, ::-1]
    keep, ids = np.unique(f.ravel(), return_inverse=True)
    return p[keep].astype("f"), ids.reshape(-1, 3).astype("i")


def normals(parts):
    """Smooth across sector boundaries, retaining creases on the seating face."""
    triangles = np.concatenate([p[f] for _, _, p, f in parts]).astype(float)
    face = trimesh.triangles.normals(triangles)[0]
    angles = trimesh.triangles.angles(triangles).ravel()
    _, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    ids = np.argsort(inverse)
    splits = np.cumsum(np.bincount(inverse))[:-1]
    flat = np.repeat(face, 3, axis=0)
    result = np.empty_like(flat)
    for group in np.split(ids, splits):
        n = flat[group]
        result[group] = (n @ n.T > 0.84) @ (angles[group, None] * n)
    result /= np.linalg.norm(result, axis=1, keepdims=True)
    return np.split(result.astype("f"), np.cumsum([f.size for _, _, _, f in parts])[:-1])


def mass_properties(parts):
    """Integrate material volumes in SI units, then apply the parallel-axis theorem."""
    props = []
    for finish, (_, _, _, density) in FINISHES.items():
        tris = [p[f] for _, mat, p, f in parts if mat == finish]
        if tris:
            geometry = np.concatenate(tris).astype(float) * 0.001
            props.append(trimesh.triangles.mass_properties(geometry, density=density))
    mass = sum(p.mass for p in props)
    com = sum(p.mass * p.center_mass for p in props) / mass
    inertia = np.zeros((3, 3))
    for p in props:
        d = p.center_mass - com
        inertia += p.inertia + p.mass * ((d @ d) * np.eye(3) - np.outer(d, d))
    moments, axes = np.linalg.eigh(inertia)
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    return mass, Gf.Vec3f(*com), Gf.Vec3f(*moments), Gf.Quatf(w, x, y, z)


def physx(prim, api, key, value):
    prim.AddAppliedSchema(f"Physx{api}API")
    types = Sdf.ValueTypeNames
    dtype = {bool: types.Bool, int: types.Int, float: types.Float}[type(value)]
    prim.CreateAttribute(f"physx{api}:{key}", dtype, custom=False).Set(value)


def materials(view, sim):
    looks, contact = {}, {}
    for name, (color, metal, rough, _) in FINISHES.items():
        path = "/kettle/Looks/" + name
        mat = UsdShade.Material.Define(view, path)
        shader = UsdShade.Shader.Define(view, path + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        looks[name] = mat
    for name, (static, dynamic) in FRICTION.items():
        mat = UsdShade.Material.Define(sim, "/kettle/Contact/" + name)
        api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0)
        contact[name] = mat
    return looks, contact


def offsets(prim):
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)


def body(view, sim, looks, contact, name, parts, height):
    path = "/kettle/" + name
    root = UsdGeom.Xform.Define(view, path)
    root.AddTranslateOp().Set(Gf.Vec3d(*((ORIGIN + [0, 0, height]) * 0.001)))
    root.AddOrientOp().Set(Gf.Quatf(1))
    parts = [(key, finish, *hull(points)) for key, finish, points in parts]
    for (key, finish, p, f), normal in zip(parts, normals(parts)):
        mesh = UsdGeom.Mesh.Define(view, f"{path}/{key}")
        # Cook in mm so the absolute plane tolerance preserves the thin steel.
        mesh.AddScaleOp().Set(Gf.Vec3f(0.001))
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p))
        mesh.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack((p.min(0), p.max(0)))))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray(len(f), 3))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal))
        mesh.SetNormalsInterpolation("faceVarying")
        mesh.CreateDisplayColorAttr([FINISHES[finish][0]])
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(looks[finish])
        shape = sim.OverridePrim(mesh.GetPath())
        UsdPhysics.CollisionAPI.Apply(shape).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(shape).CreateApproximationAttr("convexHull")
        offsets(shape)
        physx(shape, "ConvexHullCollision", "hullVertexLimit", 64)
        physx(shape, "ConvexHullCollision", "minThickness", 0.0001)
        mat = contact["Grip" if finish == "Silicone" else "Metal"]
        UsdShade.MaterialBindingAPI.Apply(shape).Bind(mat, materialPurpose="physics")

    rigid = sim.OverridePrim(path)
    rb = UsdPhysics.RigidBodyAPI.Apply(rigid)
    rb.CreateRigidBodyEnabledAttr(True)
    rb.CreateKinematicEnabledAttr(False)
    physx(rigid, "RigidBody", "disableGravity", False)
    physx(rigid, "RigidBody", "sleepThreshold", 0.0)
    physx(rigid, "ContactReport", "threshold", 0.0)
    mass, center, moments, axes = mass_properties(parts)
    api = UsdPhysics.MassAPI.Apply(rigid)
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(center)
    api.CreateDiagonalInertiaAttr(moments)
    api.CreatePrincipalAxesAttr(axes)
    print(f"{name} ({len(parts)} hulls) {mass:.6f} kg, CoM {center} m, moments {moments} kg m^2")


def main():
    view, sim = Usd.Stage.CreateInMemory(), Usd.Stage.CreateInMemory()
    for stage in (view, sim):
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdPhysics.SetStageKilogramsPerUnit(stage, 1)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/kettle").GetPrim())
    looks, contact = materials(view, sim)
    body(view, sim, looks, contact, "base", kettle(), 0)
    body(view, sim, looks, contact, "link_0", lid(), SEAT)
    view.GetRootLayer().Export(str(MODELS / f"{NAME}.usdc"))

    table = sim.DefinePrim("/Table")
    table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    for child in table.GetChildren():
        if child.HasAPI(UsdPhysics.CollisionAPI):
            offsets(child)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.GetPrimAtPath("/Table").referenceList.explicitItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    out.GetPrimAtPath("/kettle").referenceList.prependedItems = [Sdf.Reference(f"./{NAME}.usdc")]
    out.Export(str(MODELS / f"{NAME}_physics.usdc"))


if __name__ == "__main__":
    main()
