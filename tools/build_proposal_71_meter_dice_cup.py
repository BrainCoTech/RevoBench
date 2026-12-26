"""Build the metered pour from the three YCB scans. Supply the Objects directory."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import trimesh
from build_precision_weighing import layer, physx
from build_proposal_27_reindex_tubes import hull
from build_proposal_28_extract_l_piece import mesh, physics_material
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

from revobench.tabletop.verify_meter import (
    BODIES,
    DICE,
    FLOOR,
    FRICTION,
    MASSES,
    MODELS,
    RIM,
    SIZE,
    START,
    TABLE,
    TASK,
)

ROOT = MODELS.parent
SCANS = {
    "measure": (
        "065-b_cups/google_16k/textured.obj",
        "69ddd5f6382342aa44dfad22d8afcddc6107f970aef9f107c9bfad4b7b3b5f6b",
    ),
    "die": (
        "062_dice/textured.obj",
        "21b70dc584d09e94da6df24d086060dad164aeb8a6f5b9b5adb40cd202ca6cea",
    ),
    "plate": (
        "029_plate/textured.obj",
        "bbf0a5d5ff0b2c2c19207246cb47dc253f14903e443477173c08ec3a0feb2502",
    ),
}


def scan(folder, name):
    source, digest = SCANS[name]
    path = folder / source
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected scan for " + name)
    model = trimesh.load(path, process=False)
    p = model.vertices.copy()
    if name == "die":
        box = model.bounding_box_oriented.primitive
        p = (p - box.transform[:3, 3]) @ box.transform[:3, :3]
        p *= SIZE / np.ptp(p, axis=0)
    else:
        p -= model.bounds.mean(0)
        p[:, 2] -= p[:, 2].min()
        if name == "plate":
            p *= 1000
        else:
            # Fit the scan to a 56 mm barrel. Correct isolated reconstruction
            # folds inside the lower wall against the measured taper.
            p *= [1085, 1085, RIM / np.ptp(p[:, 2])]
            r = np.linalg.norm(p[:, :2], axis=1)
            bore = 25.1 + 0.017 * p[:, 2]
            fix = (p[:, 2] > 14) & (r < bore - 0.6)
            p[fix, :2] *= (bore[fix] / r[fix])[:, None]
    model.vertices = p
    texture = ROOT / "textures" / f"{TASK}_{name}.png"
    image = model.visual.material.image
    image.thumbnail((2048, 2048))
    image.save(texture)
    return model


def cup_parts():
    # The foot, floor and each angular sector of the tapered shell and
    # rolled rim are separately cooked. No solid spans the bore above the floor.
    theta = np.linspace(0, 2 * np.pi, 33)

    def ring(profile, angles):
        return np.array(
            [(r * np.cos(a), r * np.sin(a), z) for r, z in profile for a in angles]
        )

    yield "base", ring([(23.7, 0), (24, 8.8), (27.3, FLOOR)], theta[:-1])
    for i in range(32):
        angles = theta[i : i + 2]
        yield (
            f"wall_{i:02}",
            ring([(25.3, 11), (27.5, 11), (28.4, 87), (26.6, 87)], angles),
        )
        yield (
            f"rim_{i:02}",
            ring(
                [(26.6, 87), (32.6, 87), (32.6, 89.8), (31.5, RIM), (27.1, RIM)], angles
            ),
        )


def parts(model, name):
    if name == "measure":
        for key, p in cup_parts():
            yield key, p, hull(p)
    elif name == "plate":
        # Preserve the entire original plate, including the concavity.
        p, f = model.vertices, model.faces
        center = p[f].mean(axis=1)
        r = np.linalg.norm(center[:, :2], axis=1)
        azimuth = np.arctan2(center[:, 1], center[:, 0]) % (2 * np.pi)
        band = np.searchsorted([28, 75, 88, 101], r)
        group = np.where(
            band == 0, 0, 1 + 16 * (band - 1) + np.floor(azimuth * 8 / np.pi)
        )
        for i in np.unique(group):
            indices, local = np.unique(f[group == i], return_inverse=True)
            yield f"dish_{int(i):02}", p[indices], local.reshape(-1, 3)
    else:
        yield "die", model.vertices, model.faces


def finish(stage, name):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    types = Sdf.ValueTypeNames
    shader.CreateInput("roughness", types.Float).Set(0.34)
    st = UsdShade.Shader.Define(stage, path + "/UV")
    st.CreateIdAttr("UsdPrimvarReader_float2")
    st.CreateInput("varname", types.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Color")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", types.Asset).Set(
        Sdf.AssetPath(f"../textures/{TASK}_{name}.png")
    )
    tex.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
    tex.CreateInput("st", types.Float2).ConnectToSource(
        st.CreateOutput("result", types.Float2)
    )
    shader.CreateInput("diffuseColor", types.Color3f).ConnectToSource(
        tex.CreateOutput("rgb", types.Float3)
    )
    mat.CreateSurfaceOutput().ConnectToSource(
        shader.CreateOutput("surface", types.Token)
    )
    return mat


def build(models, physics):
    stage = layer()
    if physics:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(
            str(MODELS / "stack_blocks_physics.usdc"), "/Table"
        )
        physx(table, "ContactReport", "threshold", 0.0)
        for p in table.GetChildren():
            if p.HasAPI(UsdPhysics.CollisionAPI):
                physx(p, "Collision", "contactOffset", 0.00025)
                physx(p, "Collision", "restOffset", 0.0)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        materials = {name: finish(stage, name) for name in models}
    base = ("" if physics else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, name in enumerate(BODIES):
        key = "die" if name in DICE else name
        model = models[key]
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        pos = Gf.Vec3d(*((START[i] + [0, 0, TABLE]) * 0.001))
        rot = Rotation.from_euler("x", [0, 0, 90, -90, 0][i], degrees=True)
        if physics:
            obj.AddTranslateOp().Set(pos)
            x, y, z, w = rot.as_quat()
            obj.AddOrientOp().Set(Gf.Quatf(w, x, y, z))
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            UsdPhysics.MassAPI.Apply(body).CreateMassAttr(MASSES[i])
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
            mat = physics_material(stage, "/Material_" + name, *FRICTION[i])
            for label, v, f in parts(model, name):
                prim = mesh(stage, path + "/" + label, v, f)
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(
                    "convexHull"
                )
                physx(prim, "Collision", "contactOffset", 0.00025)
                physx(prim, "Collision", "restOffset", 0.0)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    mat, materialPurpose="physics"
                )
        else:
            m = Gf.Matrix4d(1).SetRotate(Gf.Matrix3d(rot.as_matrix().T.tolist()))
            obj.AddTransformOp().Set(m.SetTranslateOnly(pos))
            prim = mesh(stage, path + "/scan", model.vertices, model.faces)
            shape = UsdGeom.Mesh(prim)
            shape.CreateNormalsAttr(
                Vt.Vec3fArray.FromNumpy(model.vertex_normals.astype("f"))
            )
            shape.SetNormalsInterpolation("vertex")
            st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            )
            st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(model.visual.uv, dtype="f")))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[key])
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    if physics:
        out.GetPrimAtPath("/Table").referenceList.explicitItems = [
            Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
        ]
    out.Export(str(MODELS / (TASK + ("_physics" if physics else "") + ".usdc")))


def scene():
    stage = layer()
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    eye, aim = (0.42, 1.18, 1.46), (0.07, 0.475, 0.941)
    for name, pos, focus, focal in [
        ("Overview", (0.65, 1.82, 1.78), (0.03, 0.39, 1.10), 23),
        ("Detail", eye, aim, 26),
        ("Pick", (-0.085, 0.567, 0.927), (0.275, 0.55, 0.90), 25),
        ("Transfer", (-0.53, 0.86, 1.22), (0.091, 0.463, 0.956), 25),
        ("Release", (-0.48, 0.51, 0.98), (-0.095, 0.48, 0.934), 33),
        ("Loaded", (0.04, 0.64, 1.48), (-0.09, 0.48, 0.894), 49),
        ("Load", (-0.55, 0.422, 1.02), (-0.093, 0.48, 0.948), 32),
        ("Pour", (0.38, 0.915, 1.18), (0.04, 0.475, 0.936), 31),
        ("Mouth", (0.52, 0.32, 1.04), (0.041, 0.495, 0.927), 26),
        ("Rim", (0.49, 0.638, 1.085), (0.05, 0.495, 0.92), 27),
        ("Profile", (-0.05, 1.13, 1.02), (0.02, 0.475, 0.945), 29),
        ("Finish", (0.23, 0.84, 1.5), (0.02, 0.47, 0.864), 33),
    ]:
        cam = UsdGeom.Camera.Define(stage, "/World/" + name)
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateFocalLengthAttr(focal)
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        cam.AddTransformOp().Set(
            Gf.Matrix4d()
            .SetLookAt(Gf.Vec3d(*pos), Gf.Vec3d(*focus), Gf.Vec3d(0, 0, 1))
            .GetInverse()
        )
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(stage.GetRootLayer())
    out.customLayerData = {
        "cameraSettings": {
            "Perspective": {"position": Gf.Vec3d(*eye), "target": Gf.Vec3d(*aim)},
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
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
    scans = {name: scan(folder, name) for name in SCANS}
    build(scans, True)
    build(scans, False)
    scene()
