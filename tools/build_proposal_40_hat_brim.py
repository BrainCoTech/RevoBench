"""Refinish the bundled scans, or rebuild both layers from an upstream Objects directory."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from build_common import layer, physx, rigid
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_hat import (
    BODIES,
    DESK,
    MASSES,
    MATERIALS,
    MODELS,
    SCALE,
    TASK,
)

ROOT = MODELS.parent
SOURCES = (
    (
        "334_baseball_cap/01_baseball_cap/01/baseball_cap.glb",
        "f799ad0496949225cca4e7dca80e50863000b248accd64e3720f747b910cef25",
    ),
    ("196_notebook/base2.glb", "8c3c3fd230faa46a8812c4c39a78cbc7b39c2d746d0c41b49944e6d28a8ab06d"),
)


def scan(folder, name, source):
    path = folder / source[0]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != source[1]:
        raise ValueError("Unexpected scan for " + name)
    # Preserve the chart assignments from the original glTF materials.
    size = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + size])
    textures = {}
    for i, mat in enumerate(gltf["materials"]):
        index = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        image = gltf["images"][gltf["textures"][index]["source"]]
        suffix = "jpg" if image["mimeType"] == "image/jpeg" else "png"
        file = f"{TASK}_{name}_{i}.{suffix}"
        textures[mat["name"]] = file
    model = trimesh.load(path, process=False)
    pieces = []
    for node in sorted(model.graph.nodes_geometry):
        frame, key = model.graph.get(node)
        part = model.geometry[key].copy().apply_transform(frame)
        xyz = part.vertices[:, [0, 2, 1]] * [1, -1, 1]
        if name == "cap":
            # +Z through the top button, -Y along the visor towards the operator.
            xyz = (xyz - [0.4, 0, 0.3]) * SCALE
        else:
            xyz = (xyz - (xyz.min(0) + xyz.max(0)) / 2) * 86
        texture = textures[part.visual.material.name]
        uv = part.visual.uv
        if name == "cap" and node == "Object_2":
            # Keep the thin edge of the bill in the decomposition. Voxelising
            # the whole scan together can lose the lowest 0.6 mm of the piping.
            # Partition triangles without moving, adding or dropping any.
            centers = xyz[part.faces].mean(1)
            rim = (centers[:, 2] < 3.3) & (centers[:, 1] < -51)
            groups = np.where(
                rim, 1 + (centers[:, 0] > 0) * 8 + ((centers[:, 1] + 100) // 10).astype(int), 0
            )
            for group in np.unique(groups):
                verts, index = np.unique(part.faces[groups == group], return_inverse=True)
                key = node if group == 0 else f"edge_{group}"
                pieces.append((key, xyz[verts], index.reshape(-1, 3), uv[verts], texture))
        else:
            pieces.append((node, xyz, part.faces, uv, texture))
    vertices = np.vstack([p[1] for p in pieces])
    if name == "cap":
        # Surface normal of the tripod formed by the right panel and visor edge.
        down = np.array([0.99042798, -0.10834022, 0.08552665])
        front = np.cross(down, [0, 0, 1])
        front /= np.linalg.norm(front)
        basis = np.array([np.cross(front, down), -front, -down])
        xy = (-40, 530)
    else:
        basis = Rotation.from_euler("z", 78, degrees=True).as_matrix()
        xy = (-231, 564)
    origin = DESK + np.array([*xy, 0.12 - (vertices @ basis[2]).min()]) / 1000
    return origin, basis, pieces


def smooth_normals(pieces):
    """Area-weighted normals across UV splits and the visor partitions."""
    lengths = [len(p) for _, p, *_ in pieces]
    vertices = np.vstack([p for _, p, *_ in pieces])
    faces = np.vstack([f + i for i, (_, _, f, *_) in zip(np.cumsum([0] + lengths), pieces)])
    _, ids = np.unique(vertices.round(4), axis=0, return_inverse=True)
    ids = ids.ravel()
    a, b, c = vertices[faces].transpose(1, 0, 2)
    normals = np.zeros((ids.max() + 1, 3))
    for corner in ids[faces].T:
        np.add.at(normals, corner, np.cross(b - a, c - a))
    normals /= np.maximum(1e-12, np.linalg.norm(normals, axis=1, keepdims=True))
    return np.split(normals[ids].astype("f"), np.cumsum(lengths)[:-1])


def texels(points, faces, uv, size):
    """Rasterize the original UV charts to local millimetres in small batches."""
    coords = uv * size - 0.5
    for start in range(0, len(faces), 1024):
        f = faces[start : start + 1024]
        tri = coords[f]
        origin = np.ceil(tri.min(1)).astype(int)
        width, height = (np.floor(tri.max(1)).astype(int) - origin + 1).T
        count = width * height
        i = np.repeat(np.arange(len(f)), count)
        j = np.arange(len(i)) - (np.cumsum(count) - count)[i]
        x, y = origin[i].T
        x += j % width[i]
        y += j // width[i]
        a, b, c = tri.transpose(1, 0, 2)
        bx, by = (b - a).T
        cx, cy = (c - a).T
        det = bx * cy - by * cx
        px, py = x - a[i, 0], y - a[i, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (px * cy[i] - py * cx[i]) / det[i]
            v = (py * bx[i] - px * by[i]) / det[i]
        keep = (u >= 0) & (v >= 0) & (u + v <= 1)
        w = np.column_stack((1 - u - v, u, v))[keep]
        yield y[keep], x[keep], np.einsum("ij,ijk->ik", w, points[f[i[keep]]])


def topstitch(distance, length):
    """A folded seam between two lines of short lockstitches."""
    d = abs(distance)
    fold = -31 * np.exp(-((d / 0.49) ** 2)) + 9 * np.exp(-(((d - 1) / 0.55) ** 2))
    thread = np.exp(-(((d - 1.95) / 0.26) ** 2))
    return fold + thread * np.where(length % 2.65 < 2.02, 39, -16)


def twill(xyz, trim):
    x, y, z = xyz.T
    # The scanned button sits at (0, 33). Grade the six panels toward
    # the centre of the sweatband as they descend the wrinkled shell.
    dy = (y - 18 - z * (15 / 90)) * 0.89
    a = np.arctan2(x, -dy)
    r = np.hypot(x, dy)
    s = r * np.sin((a + np.pi / 6) % (np.pi / 3) - np.pi / 6)
    t = np.hypot(r, z - 90)
    visor = np.clip((-y - 45) / 14, 0, 1) * np.clip((33 - z) / 6, 0, 1)
    detail = topstitch(s, t) * np.clip((z - 6) / 4, 0, 1)
    detail += topstitch(z - 7.5, a * 64)
    # Parallel rows of stitching around the curved bill.
    d = np.hypot(x, (y + 48) * 1.08)
    rows = ((d - 44 + 2) % 4) - 2
    stitching = np.where(
        (d > 42) & (d < 61),
        np.exp(-((rows / 0.32) ** 2)) * np.where((a * 65) % 2.9 < 2.1, 28, -14),
        0,
    )
    detail = detail * (1 - visor) + stitching * visor
    # Six thread bound ventilation eyelets.
    offset = r * np.sin(a % (np.pi / 3) - np.pi / 6)
    eye = np.hypot(offset, (z - 73) * 1.6)
    detail += 22 * np.exp(-(((eye - 2.1) / 0.42) ** 2)) - 47 * np.exp(-((eye / 1.32) ** 4))
    if trim:
        detail = -16 + 8 * np.cos(0.5 * x) * np.exp(-(((z - 91) / 3) ** 2))
    # Work in local cloth coordinates so the weave stays continuous across charts.
    weave = 6 * np.sin(10.3 * (s + 0.68 * t)) + 3 * np.cos(14 * s - 3 * t)
    weave = weave * (1 - visor) + 6 * visor * np.sin(10 * x - 6 * y)
    return [61, 105, 107] + (detail + weave - 6 * visor)[:, None]


def linen(xyz):
    x, y, z = xyz.T
    # A clothbound journal with a pressed hinge, sewn edge and paper signatures.
    warp = np.cos((x + 0.03 * np.sin(1.3 * y)) * 10)
    weft = np.sin(12.4 * y + 0.25 * np.cos(1.1 * x))
    grain = 8 * warp + 6 * weft + 5 * warp * weft
    edge = np.minimum(81.5 - abs(x), 54.2 - abs(y))
    stitch = np.exp(-(((edge - 3.3) / 0.28) ** 2)) * np.where((x + y) % 2.8 < 2.0, 51, -12)
    spine = -43 * np.exp(-(((y - 46) / 1.2) ** 2)) + 16 * np.exp(-(((y - 44.5) / 0.6) ** 2))
    color = [155, 78, 44] + (grain + stitch + spine)[:, None]
    color[y > 47] *= 0.70
    # Fine gilded rules, with matching head and tail bands on the spine.
    rule = (abs(edge - 6.5) < 0.28) | ((y > 47) & (abs(abs(x) - 68) < 1))
    color[rule] = [210, 167, 95]
    pages = (abs(z) < 5.65) & (y < 52)
    lines = 9 * np.sin(19 * z) - 24 * np.exp(-(((z % 1.45 - 0.4) / 0.12) ** 2))
    color[pages] = [223, 204, 167] + lines[pages, None]
    return color


def weave_textures(name, pieces):
    from PIL import Image
    from scipy.ndimage import distance_transform_edt

    rng = np.random.default_rng(400)
    for file in sorted({item[-1] for item in pieces}):
        trim = file.endswith("_cap_0.jpg")
        size = 2048 if name == "notebook" else (1024 if trim else 3072)
        pixels = np.zeros((size, size, 3), np.uint8)
        for _, p, f, uv, image in pieces:
            if file != image:
                continue
            for i, j, xyz in texels(p, f, uv, size):
                color = linen(xyz) if name == "notebook" else twill(xyz, trim)
                color += rng.normal(0, 5, (len(color), 1))
                pixels[i, j] = color.clip(1, 255)
        # Extend island edges into the gutters to keep lower mip levels clean.
        gap = pixels[:, :, 0] == 0
        dist, nearest = distance_transform_edt(gap, return_indices=True)
        pad = gap & (dist < 16)
        pixels[pad] = pixels[nearest[0][pad], nearest[1][pad]]
        Image.fromarray(pixels[::-1]).save(ROOT / "textures" / file, quality=96, subsampling=0)


def refinish(stage):
    """Rebake the packaged scans directly, preserving every collision triangle."""
    physics = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
    for name in BODIES:
        body = stage.GetPrimAtPath("/World/Objects/" + name)
        # Start at the exact pose encoded by the collider's float quaternion.
        shape = UsdGeom.Xformable(physics.GetPrimAtPath("/Objects/" + name))
        body.GetAttribute("xformOp:transform").Set(shape.GetLocalTransformation())
        pieces = []
        for prim in body.GetChildren():
            mesh = UsdGeom.Mesh(prim)
            p = np.asarray(mesh.GetPointsAttr().Get(), dtype=float) * 1000
            f = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            uv = np.asarray(prim.GetAttribute("primvars:st").Get(), dtype=float)
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            file = mat.GetPrim().GetChild("Color").GetAttribute("inputs:file").Get()
            pieces.append((prim.GetName(), p, f, uv, Path(file.path).name))
            mat.GetPrim().GetChild("Surface").GetAttribute("inputs:roughness").Set(0.85)
        weave_textures(name, pieces)
        for prim, n in zip(body.GetChildren(), smooth_normals(pieces), strict=True):
            item = UsdGeom.Mesh(prim)
            item.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n))
            item.SetNormalsInterpolation("vertex")


def cloth_inertia(prim, mass, pieces):
    # A thin sewn shell. The visor and folded sweatband have more mass per unit area.
    # Integrate on the original triangles, independent of convex hull overlap.
    tri = np.concatenate([p[f] for _, p, f, *_ in pieces]) / 1000
    c = tri.mean(1)
    reinforced = np.where(c[:, 1] < -0.0063 * SCALE, 2.5, 4.0)
    weights = trimesh.triangles.area(tri) * np.where(c[:, 2] < 0.003 * SCALE, reinforced, 1)
    weights *= mass / weights.sum()
    center = np.average(c, axis=0, weights=weights)
    rel = tri - center
    terms = np.concatenate((rel, rel.sum(1, keepdims=True)), axis=1)
    cov = np.einsum("n,nij,nik->jk", weights / 12, terms, terms)
    values, axes = np.linalg.eigh(np.eye(3) * np.trace(cov) - cov)
    axes[:, 0] *= np.linalg.det(axes)
    api = UsdPhysics.MassAPI(prim)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
    api.CreatePrincipalAxesAttr(quat(axes))


def quat(basis):
    x, y, z, w = Rotation.from_matrix(basis).as_quat()
    return Gf.Quatf(w, x, y, z)


def surface(stage, file):
    path = "/World/Looks/" + Path(file).stem
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.77)
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("../textures/" + file))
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
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")
    api = UsdPhysics.MeshCollisionAPI.Apply(prim)
    if prim.GetName().startswith("edge_"):
        api.CreateApproximationAttr("convexHull")
        return
    api.CreateApproximationAttr("convexDecomposition")
    prim.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
    for key, value in (
        ("maxConvexHulls", 128),
        ("hullVertexLimit", 64),
        ("voxelResolution", 4000000),
        ("errorPercentage", 0.02),
        ("shrinkWrap", True),
    ):
        types = {
            bool: Sdf.ValueTypeNames.Bool,
            int: Sdf.ValueTypeNames.Int,
            float: Sdf.ValueTypeNames.Float,
        }
        prim.CreateAttribute(
            "physxConvexDecompositionCollision:" + key, types[type(value)], False
        ).Set(value)


def build(items, physical):
    stage = layer()
    if physical:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    base = ("" if physical else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, (name, (origin, basis, pieces)) in enumerate(zip(BODIES, items, strict=True)):
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        pos = Gf.Vec3d(*origin)
        if physical:
            obj.AddTranslateOp().Set(pos)
            obj.AddOrientOp().Set(quat(basis))
            prim = obj.GetPrim()
            rigid(prim, MASSES[i])
            rb = UsdPhysics.RigidBodyAPI(prim)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            if name == "cap":
                cloth_inertia(prim, MASSES[i], pieces)
            physx(prim, "ContactReport", "threshold", 0.0)
            mat = physics_material(stage, "/" + name + "Material", *MATERIALS[i][:2])
        else:
            obj.AddTransformOp()
        for key, points, faces, uv, file in pieces:
            prim = mesh(stage, path + "/" + key, points, faces)
            if physical:
                collision(prim, mat)
            else:
                UsdGeom.Mesh(prim).CreateDoubleSidedAttr(True)
                st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                    "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
                )
                st.Set(Vt.Vec2fArray.FromNumpy(np.array(uv, dtype="f")))
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(surface(stage, file))
    if not physical:
        refinish(stage)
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
    cameras = [
        ("Overview", (-0.58, 1.86, 1.76), (0.0, 0.40, 1.09), 24),
        ("Detail", (0.59, 1.24, 1.51), (-0.033, 0.494, 0.95), 30),
        ("Profile", (-0.71, 0.72, 1.065), (-0.025, 0.49, 0.961), 29),
        ("Visor", (0.065, 0.12, 1.058), (-0.028, 0.50, 0.957), 18),
        ("Pinch", (-0.212, 0.127, 1.032), (-0.042, 0.475, 0.965), 19),
        ("Transfer", (-0.345, 0.94, 1.21), (-0.02, 0.505, 1.011), 27),
        ("Finish", (-0.108, 0.118, 1.175), (-0.074, 0.515, 0.895), 19),
    ]
    for name, eye, focus, focal in cameras:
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
                "position": Gf.Vec3d(*cameras[1][1]),
                "target": Gf.Vec3d(*cameras[1][2]),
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
    parser.add_argument("objects", type=Path, nargs="?")
    folder = parser.parse_args().objects
    if folder is None:
        stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
        refinish(stage)
        stage.GetRootLayer().Save()
    else:
        items = [scan(folder, name, src) for name, src in zip(BODIES, SOURCES, strict=True)]
        build(items, True)
        build(items, False)
        scene()
