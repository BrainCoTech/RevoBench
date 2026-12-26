"""Convert the two original glTF scans. Supply the upstream Objects directory."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_hat import BODIES, DESK, MASSES, MATERIALS, MODELS, SCALE, TASK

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
    # Copy the original encoded base colour images without re-packing an atlas.
    size = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + size])
    textures = {}
    for i, mat in enumerate(gltf["materials"]):
        index = mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        image = gltf["images"][gltf["textures"][index]["source"]]
        view = gltf["bufferViews"][image["bufferView"]]
        start = 28 + size + view.get("byteOffset", 0)
        suffix = "jpg" if image["mimeType"] == "image/jpeg" else "png"
        file = f"{TASK}_{name}_{i}.{suffix}"
        (ROOT / "textures" / file).write_bytes(data[start : start + view["byteLength"]])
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
            rb = UsdPhysics.RigidBodyAPI.Apply(prim)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(MASSES[i])
            if name == "cap":
                cloth_inertia(prim, MASSES[i], pieces)
            physx(prim, "RigidBody", "sleepThreshold", 0.0)
            physx(prim, "ContactReport", "threshold", 0.0)
            mat = physics_material(stage, "/" + name + "Material", *MATERIALS[i][:2])
        else:
            matrix = Gf.Matrix4d(1).SetRotate(Gf.Matrix3d(basis.T.tolist()))
            obj.AddTransformOp().Set(matrix.SetTranslateOnly(pos))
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
    parser.add_argument("objects", type=Path)
    folder = parser.parse_args().objects
    items = [scan(folder, name, src) for name, src in zip(BODIES, SOURCES, strict=True)]
    build(items, True)
    build(items, False)
    scene()
