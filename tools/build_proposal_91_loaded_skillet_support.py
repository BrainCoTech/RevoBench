"""Build the scanned skillet, lemon and stone coaster for a two-handed carry."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_skillet import (
    BODIES,
    DESK,
    FLOOR,
    FRUIT,
    GRIP,
    MASSES,
    MODELS,
    START,
    START_YAW,
    STONE,
    TASK,
    YAW,
)

ROOT = MODELS.parent
SCANS = {
    "skillet": (
        "027-a_skillet/google_16k/textured.obj",
        "8e0dfe62b3d96f8f7ce46b26426170f0a7de3f3aa0387de41ebfd78767d924a6",
    ),
    "lemon": (
        "014_lemon/textured.obj",
        "75612e60a41fb3d5339d6feb1c0826f515b67ad5a35bd84c5dd6276cb22a969a",
    ),
    "coaster": (
        "137_coaster/base0.glb",
        "982bb9441fa9296c183b952004069161a833a5031ec67e3229114dc430b4a382",
    ),
}


def section(points, faces, uv, cut, side):
    """Clip on a chord and walk its boundary in winding order across UV seams."""
    p, f, tex = trimesh.intersections.slice_faces_plane(
        points, faces, [side, 0, 0], np.array([cut, 0, 0]), uv=uv
    )
    edges = trimesh.geometry.faces_to_edges(f)
    edges = edges[(np.abs(p[edges, 0] - cut) < 1e-7).all(axis=1)]
    # Identify coincident positions without merging separate texture coordinates.
    _, ids = np.unique(p.round(7), axis=0, return_inverse=True)
    successor = {ids[a]: (a, ids[b]) for a, b in edges}
    start = ids[edges[0, 0]]
    ring = []
    current = start
    while current in successor:
        a, current = successor.pop(current)
        ring.append(a)
    if current != start or successor:
        raise ValueError("Expected one closed skillet cross-section")
    return p, f, tex, np.array(ring)


def profile(points, ring):
    """Match the two lips, then parameterize inside and outside by arc length."""
    y, z = points[ring, 1:].T
    ring = np.roll(ring, -np.argmax(np.where(y < 0, z, -1)))
    y, z = points[ring, 1:].T
    other = np.argmax(np.where(y > 0, z, -1))
    ring = np.r_[ring, ring[0]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points[ring], axis=0), axis=1))]
    return ring, np.interp(s, [0, s[other], s[-1]], [0, 1, 2])


def repair(model):
    # Take the full heel, wall and rolled lip from the intact side of the same
    # scan. The first chord removes the torn ends as well as the missing arc.
    p = model.vertices * 1000 + [132, -19.4, 0]
    p[:, 2] = np.maximum(0, p[:, 2])
    a, fa, ua, ra = section(p, model.faces, model.visual.uv, -83, 1)
    donor = Rotation.from_euler("z", -102, degrees=True).apply(p)
    b, fb, ub, rb = section(donor, model.faces, model.visual.uv, -101, -1)
    # Spread the donor's 81-degree arc over 100 degrees with no change in
    # radial profile, height or wall thickness. Keep both cut edges disjoint.
    angle = np.arctan2(b[:, 1], -b[:, 0]) * 1.24
    radius = np.linalg.norm(b[:, :2], axis=1)
    b[:, :2] = radius[:, None] * np.column_stack((-np.cos(angle), np.sin(angle)))

    ra, sa = profile(a, ra)
    rb, sb = profile(b, rb[::-1])
    # Stitch every source edge exactly once. Continue the donor's UVs across
    # the narrow join without interpolating across unrelated atlas islands.
    seam_uv = np.column_stack([np.interp(sa, sb, col) for col in ub[rb].T])
    points = np.vstack((a, b, a[ra]))
    uv = np.vstack((ua, ub, seam_uv))
    left = len(a) + len(b) + np.arange(len(ra))
    right = len(a) + rb
    seam = []
    i = j = 0
    for advance_left in np.argsort(np.r_[sa[1:], sb[1:]], kind="stable") < len(sa) - 1:
        if advance_left:
            seam.append((left[i], right[j], left[i + 1]))
            i += 1
        else:
            seam.append((left[i], right[j], right[j + 1]))
            j += 1
    faces = np.vstack((fa, fb + len(a), seam))
    # Weld the seam for normals and the topology check only. UV seams still
    # need multiple vertices with identical positions in the final mesh.
    points, ids = np.unique(points.round(7), axis=0, return_inverse=True)
    solid = trimesh.Trimesh(points, ids[faces], process=False)
    if not solid.is_volume:
        raise ValueError("Incomplete skillet surface")
    return points[ids], faces, uv, solid.vertex_normals[ids]


def skillet_mass(api, parts):
    """Integrate the solid scan once, independent of overlapping convex hulls."""
    mount = Rotation.from_euler("z", YAW, degrees=True)
    triangles = np.vstack([p[f] for _, p, f, *_ in parts])
    # Put the handle joint at x=0. A closing face on that plane contributes
    # zero to the volume integrals. Clip crossing triangles on both sides.
    origin = np.array([0.137, 0, 0])
    points = mount.inv().apply(triangles.reshape(-1, 3)) * 0.001 - origin
    faces = np.arange(len(points)).reshape(-1, 3)
    props = []
    # Aluminium pan (299.66 cm³) and moulded phenolic grip (72.63 cm³).
    for side, density in [(-1, 2700), (1, 1250)]:
        p, f, _ = trimesh.intersections.slice_faces_plane(
            points, faces, [side, 0, 0], np.zeros(3)
        )
        props.append(trimesh.triangles.mass_properties(p[f], density=density))
    mass = sum(t.mass for t in props)
    if not np.isclose(mass, MASSES[0], atol=1e-6):
        raise ValueError(f"Unexpected skillet mass: {mass}")
    center = sum(t.center_mass * t.mass for t in props) / mass
    inertia = np.zeros((3, 3))
    for t in props:
        d = t.center_mass - center
        inertia += t.inertia + t.mass * ((d @ d) * np.eye(3) - np.outer(d, d))
    values, axes = np.linalg.eigh(inertia)
    axes[:, 0] *= np.linalg.det(axes)
    x, y, z, w = (mount * Rotation.from_matrix(axes)).as_quat()
    api.CreateMassAttr(float(mass))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*mount.apply(center + origin)))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
    api.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))


def scan(folder, name):
    source, digest = SCANS[name]
    path = folder / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected scan for {name}")
    model = trimesh.load(path, process=False)
    if name == "coaster":
        model = model.to_geometry()
        model.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        image = model.visual.material.baseColorTexture
    else:
        image = model.visual.material.image
    points = (model.vertices - model.bounds.mean(0)) * 1000
    if name == "coaster":
        points *= 160 / np.ptp(points, axis=0).max()
        points[:, 2] -= points[:, 2].min()
    image.convert("RGB").save(ROOT / "textures" / f"{TASK}_{name}.jpg", quality=94, subsampling=0)
    if name == "skillet":
        points, faces, uv, normals = repair(model)
    else:
        model.vertices = points
        faces, uv, normals = model.faces, model.visual.uv, model.vertex_normals
        if name == "coaster":
            # The raised lip makes a solid cylinder overestimate the volume.
            # 0.350 kg / (140321.99 mm³ × 1e-9) = 2494 kg/m³, dense stone.
            model.merge_vertices(merge_tex=True, merge_norm=True)
            if not model.is_volume or not 1800 <= MASSES[2] / (model.volume * 1e-9) <= 2500:
                raise ValueError("Unexpected stone trivet density")
    center = points[faces].mean(axis=1)
    if name == "skillet":
        x, y, z = center.T
        radius = np.hypot(x, y)
        # Split the heel and upright wall at each azimuth. Leave the cooking
        # surface and handle eye open.
        sector = np.floor((np.arctan2(y, x) % (2 * np.pi)) * 36 / (2 * np.pi)).astype(int)
        group = np.where(radius < 111, 0, 1 + sector + 36 * (z > 5.5))
        handle = (x > 137) & (abs(y) < 32)
        group[handle] = 100 + np.searchsorted([170, 199, 226, 253, 280, 300, 315, 328], x[handle])
        group[(x > 298) & (y < -7)] += 10
        mount = Rotation.from_euler("z", YAW, degrees=True)
        points, normals = mount.apply(points), mount.apply(normals)
    elif name == "lemon":
        group = np.argmax(np.column_stack((center, -center)), axis=1)
    else:
        group = np.zeros(len(faces), int)
    print(name, len(faces), np.ptp(points, axis=0), points.min(0), len(np.unique(group)))
    parts = []
    for i in np.unique(group):
        indices, local = np.unique(faces[group == i].ravel(), return_inverse=True)
        verts = points[indices]
        if np.linalg.matrix_rank(verts - verts.mean(0)) != 3:
            raise ValueError(f"Degenerate convex hull {name}/{i}")
        label = "scan"
        if name == "skillet":
            label = (
                "floor" if i == 0 else ("handle" if i >= 100 else ("heel" if i <= 36 else "wall"))
            )
        parts.append(
            (
                f"{label}_{i:03}",
                verts,
                local.reshape(-1, 3),
                uv[indices],
                normals[indices],
            )
        )
    return parts


def surface(stage, name):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
        {"skillet": 0.34, "lemon": 0.55, "coaster": 0.68}[name]
    )
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(f"../textures/{TASK}_{name}.jpg")
    )
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex.ConnectableAPI(), "rgb"
    )
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def collision(prim, material):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def build(items, physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        materials = [
            physics_material(stage, path, *friction[:2])
            for path, friction in zip(
                ("/Grip", "/Fruit", "/Stone", "/Floor"), (GRIP, FRUIT, STONE, FLOOR), strict=True
            )
        ]
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, name in enumerate(BODIES):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        origin = Gf.Vec3d(*(DESK + START[i] * 0.001))
        yaw = np.radians(START_YAW if name == "skillet" else 0.0)
        orientation = Gf.Quatf(np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        if physical:
            obj.AddTranslateOp().Set(origin)
            obj.AddOrientOp().Set(orientation)
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            mass = UsdPhysics.MassAPI.Apply(body)
            if name == "skillet":
                skillet_mass(mass, items[name])
            else:
                mass.CreateMassAttr(MASSES[i])
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
        else:
            matrix = Gf.Matrix4d(1).SetRotate(Gf.Rotation(orientation))
            obj.AddTransformOp().Set(matrix.SetTranslateOnly(origin))
            material = surface(stage, name)
        for key, points, faces, uv, normals in items[name]:
            prim = mesh(stage, path + "/" + key, points, faces)
            if physical:
                collision(prim, materials[3 if key.startswith("floor") else i])
                continue
            if normals is not None:
                shape = UsdGeom.Mesh(prim)
                shape.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype("f")))
                shape.SetNormalsInterpolation("vertex")
            st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            )
            st.Set(Vt.Vec2fArray.FromNumpy(np.array(uv, dtype="f")))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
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
    for name, eye, focus, focal in [
        ("Overview", (-0.64, 1.89, 1.79), (0, 0.36, 1.09), 23),
        ("Detail", (0.49, 1.35, 1.875), (-0.09, 0.43, 0.99), 29),
        ("Profile", (-1.22, 0.70, 1.20), (-0.09, 0.43, 1.0), 27),
        ("Grip", (-0.03, 1.23, 1.30), (-0.085, 0.46, 0.96), 25),
        ("Rim", (-0.45, 0.62, 0.99), (-0.139, 0.475, 0.871), 27),
        ("Opposition", (0.14, 0.55, 1.08), (-0.20, 0.53, 0.90), 32),
        ("Support", (-0.56, 0.91, 1.07), (-0.25, 0.55, 0.936), 28),
        ("Handle", (0.36, 0.72, 1.19), (0.075, 0.375, 0.964), 28),
        ("Finish", (0.04, 1.34, 1.89), (-0.15, 0.49, 0.92), 31),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*focus), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    root = stage.GetRootLayer()
    root.customLayerData = {
        "cameraSettings": {
            "Perspective": {
                "position": Gf.Vec3d(0.49, 1.35, 1.875),
                "target": Gf.Vec3d(-0.09, 0.43, 0.99),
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
    (ROOT / "scenes" / f"{TASK}.usda").write_text(
        out.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", type=Path)
    folder = parser.parse_args().objects
    items = {name: scan(folder, name) for name in BODIES}
    build(items, True)
    build(items, False)
    scene()
