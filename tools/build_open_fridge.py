"""Convert 3D Assets' freestanding fridge-freezer v1 into display and PhysX layers."""

import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
from build_bun_weighing import hull, object_pair, slab
from build_precision_weighing import MODELS, box, layer, mm, xform
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

SOURCE_SHA256 = "f52ddaff33600b71d96cb614e48b3dda9735b10c2f04ceb7e31818b5e3270832"
ORIGIN = (701, 718, 0)
YAW = -15
SILVER = (0.47, 0.52, 0.56)
STEEL = (0.16, 0.19, 0.22)
WHITE = (0.86, 0.89, 0.91)
DARK = (0.016, 0.024, 0.036)
TINT = (0.46, 0.67, 0.72)


def source_parts(path):
    """Decode the pinned GLB's KHR_mesh_quantization triangle lists (signed int16)."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected 3D Assets model 14039 v1")
    size = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20 : 20 + size])
    for node in doc["nodes"]:
        if "mesh" not in node:
            continue
        (primitive,) = doc["meshes"][node["mesh"]]["primitives"]
        a = doc["accessors"][primitive["attributes"]["POSITION"]]
        view = doc["bufferViews"][a["bufferView"]]
        pos = np.ndarray(
            (a["count"], 3),
            "<i2",
            buffer=data,
            offset=28 + size + view["byteOffset"] + a["byteOffset"],
            strides=(view["byteStride"], 2),
        )
        xyz = 1000 * (pos / 32767 * node["scale"] + node["translation"])
        yield node["name"], doc["materials"][primitive["material"]]["name"], xyz.reshape(-1, 3, 3)


def finish(root, name, color, metallic=0, roughness=0.36, glow=False):
    material = UsdShade.Material.Define(root.GetStage(), root.GetPath().AppendChild(name))
    shader = UsdShade.Shader.Define(root.GetStage(), material.GetPath().AppendChild("surface"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    if glow:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color)
    material.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    )
    return material


def bind(part, mat):
    UsdShade.MaterialBindingAPI.Apply(part.GetPrim()).Bind(mat)


def triangles(root, name, faces, material):
    # Mirror across the cabinet centre to put the hinge on the right.
    v = faces[:, ::-1, :].reshape(-1, 3)
    v = v[:, [0, 2, 1]] * [-0.001, -0.001, 0.001]
    mesh = UsdGeom.Mesh.Define(root.GetStage(), root.GetPath().AppendChild(name))
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(list(range(len(v))))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    bind(mesh, material)


def appliance(source, case, door):
    steel = finish(case, "steel", STEEL, 0.63, 0.32)
    materials = {
        "carcass": steel,
        "metal": finish(case, "chrome", SILVER, 0.72, 0.23),
        "dark": finish(case, "trim", DARK),
        "neutral": finish(case, "liner", WHITE),
        "glass": finish(case, "shelves", TINT, 0.17, 0.2),
    }
    for i, (name, kind, v) in enumerate(source_parts(source)):
        parent = case
        if name == "door-fridge":
            # Return the baked 106-degree open pose to the hinge's closed frame.
            v = Rotation.from_euler("y", 106, degrees=True).apply(
                v.reshape(-1, 3) - [-300, 700, 241.5]
            )
            v = v.reshape(-1, 3, 3) + [0, 700, 0]
            parent = door
        elif name.startswith("door-freezer"):
            v += [0, 92, 0]
        else:
            if kind == "carcass":
                # Remove the two solid front triangles, retaining the shell and bevels.
                v = v[~(v[:, :, 2] > 299.8).all(axis=1)]
            if kind == "glass":
                # The source display sits in world space. Attach it to the moving panel.
                screen = (v[:, :, 2] > 350).all(axis=1)
                triangles(door, "display", v[screen] + [300, 0, -296], materials["dark"])
                v = v[~screen]
            v += [300, 0, -312]
        triangles(parent, f"part_{i}_{kind}", v, materials[kind])
    for name, xyz, size in [
        ("left", (-580, 24, 1265), (27, 28, 1110)),
        ("right", (-20, 24, 1265), (27, 28, 1110)),
        ("top", (-300, 24, 1826), (581, 28, 35)),
        ("base", (-300, 24, 398), (582, 28, 634)),
    ]:
        bind(box(case, name, xyz, size, WHITE), materials["neutral"])
    # Leave an exposed graphite gasket around the moulded inner door panel.
    bind(
        slab(door, "lining", (-300, 10.4, 1269), (508, 3, 1048), 8, WHITE, 1), materials["neutral"]
    )
    for i, h in enumerate((827.5, 1276.5, 1725.5)):
        bind(box(door, f"lip_{i}", (-300, 48, h + 34), (486, 2, 7), SILVER), materials["metal"])
    led = finish(case, "led", (0.22, 0.85, 1.0), glow=True)
    for i, (x, z, w, h) in enumerate(
        [
            (0, 0, 2, 19),
            (13, 0, 2, 19),
            (6, 0, 12, 2),
            (13, -8, 2, 10),
            (24, 9, 4, 4),
            (35, 0, 2, 19),
            (41, 9, 13, 2),
            (41, -9, 13, 2),
        ]
    ):
        bind(box(door, f"digit_{i}", (-133 + x, -67.3, 1763 + z), (w, 0.6, h), WHITE), led)
    bind(
        box(case, "light", (-300, 104, 1799), (389, 40, 7), WHITE),
        finish(case, "lamp", (0.88, 0.93, 1.0), glow=True),
    )


def stock(case):
    # Fixed shelf dressing. The task ends outside the cabinet.
    for i, (x, z, color) in enumerate(
        [
            (-487, 989, (0.89, 0.23, 0.022)),
            (-399, 989, (0.88, 0.41, 0.031)),
            (-311, 989, (0.82, 0.88, 0.89)),
            (-134, 1338, (0.05, 0.37, 0.23)),
            (-222, 1338, (0.036, 0.31, 0.23)),
            (-310, 1338, (0.91, 0.54, 0.065)),
        ]
    ):
        bottle = xform(case.GetStage(), f"/World/Fridge/bottle_{i}", (x, 172, z))
        hull(bottle, "body", [(32, 0), (36, 5), (36, 175), (35, 180), (19, 211), (19, 229)], color)
        hull(bottle, "cap", [(21, 225), (21, 240), (20, 241)], DARK if i < 3 else WHITE)
        hull(bottle, "label", [(36.3, 55), (36.3, 138)], WHITE)
        hull(bottle, "stripe", [(36.6, 67), (36.6, 78)], color)
        hull(bottle, "band", [(36.6, 113), (36.6, 118)], STEEL)
    for i, z in enumerate((990, 1064, 1138)):
        slab(case, "box_" + str(i), (-150, 185, z + 32), (174, 215, 64), 12, (0.68, 0.805, 0.82))
        slab(case, "lid_" + str(i), (-150, 185, z + 68), (179, 220, 9), 12, (0.032, 0.29, 0.29))


def post(root, name, position, radius, height):
    line = xform(root.GetStage(), str(root.GetPath().AppendChild(name)), position)
    hull(line, "shape", [(radius, -height / 2), (radius, height / 2)], None)


def physical(sim, case, door, rot):
    # All cabinet dimensions and the handle axis are in the local hinge frame.
    for name, xyz, size in [
        ("left", (-580, 311, 1260), (40, 599, 1100)),
        ("right", (-20, 311, 1260), (40, 599, 1100)),
        ("top", (-300, 312, 1827), (600, 600, 46)),
        ("back", (-300, 571, 1260), (600, 78, 1090)),
        ("freezer", (-300, 275, 386), (600, 670, 612)),
        ("divider", (-300, 312, 703), (600, 600, 22)),
        ("plinth", (-300, 345, 40), (580, 500, 80)),
        ("crisper", (-300, 283, 815), (500, 450, 170)),
    ]:
        box(case, name, xyz, size, None)
    for i, z in enumerate((984.5, 1333.5, 1682.5)):
        box(case, f"shelf_{i}", (-300, 282, z), (515, 475, 9), None)
    for i, x in enumerate((-487, -399, -311, -134, -222, -310)):
        post(case, f"bottle_{i}", (x, 172, 1109 if i < 3 else 1458), 36, 240)
    box(case, "containers", (-150, 185, 1100), (179, 220, 220), None)
    box(door, "panel", (-300, -33, 1269), (600, 55, 1138), None)
    box(door, "seal", (-300, 3, 1269), (550, 17, 1088), None)
    for i, h in enumerate((827.5, 1276.5, 1725.5)):
        box(door, f"bin_{i}", (-300, 22.5, h), (490, 50, 75), None)
    post(door, "handle", (-545, -110.5, 1269), 11, 705.6)
    for i, z in enumerate((934.3, 1603.7)):
        box(door, f"bracket_{i}", (-545, -86, z), (16, 50, 16), None)
    joint = UsdPhysics.RevoluteJoint.Define(sim, "/Hinge")
    joint.CreateBody1Rel().SetTargets([door.GetPath()])
    joint.CreateLocalPos0Attr(Gf.Vec3f(mm(ORIGIN)))
    joint.CreateLocalRot0Attr(rot)
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(0)
    joint.CreateUpperLimitAttr(106)
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular")
    drive.CreateTypeAttr("force")
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(0.041)
    drive.CreateTargetVelocityAttr(0.0)


def main(path):
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(0.82)
    mat.CreateDynamicFrictionAttr(0.68)
    mat.CreateRestitutionAttr(0.0)
    case = xform(view, "/World/Fridge", ORIGIN)
    fixed = xform(sim, "/Cabinet", ORIGIN)
    door, panel = object_pair(view, sim, "door", "/Door", ORIGIN, 7.6)
    rot = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), YAW).GetQuat())
    for prim in (case, fixed, door, panel):
        if not prim.HasAttribute("xformOp:orient"):
            UsdGeom.Xformable(prim).AddOrientOp()
        prim.GetAttribute("xformOp:orient").Set(rot)
    appliance(path, case, door)
    stock(case)
    physical(sim, fixed, panel, rot)
    view.GetRootLayer().Export(str(MODELS / "open_fridge.usdc"))
    sim.GetRootLayer().Export(str(MODELS / "open_fridge_physics.usdc"))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
