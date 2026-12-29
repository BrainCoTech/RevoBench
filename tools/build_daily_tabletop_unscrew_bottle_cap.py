"""Rebuild the 450 ml PET bottle and its three-start sports closure.

Dimensions are in mm. Each part is a single closed convex solid shared by
the display, MT and PhysX. Only the exterior normals and print vary visually.
"""

import numpy as np
import trimesh
from build_common import layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from build_unscrew_label import ATLAS, LABEL, TILE, artwork
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

from revobench.tabletop.verify_unscrew import (
    BODIES,
    CAP_BASE,
    CAP_RADIUS,
    GRIP,
    LUG_BOTTOM,
    LUG_HALF,
    LUG_HEIGHT,
    LUG_RADIUS,
    MASSES,
    MODELS,
    MOUTH,
    ORIGIN,
    PLAY,
    RADIUS,
    RAIL_HEIGHT,
    RISE,
    TASK,
    THREAD,
    TRACK_END,
    WATER_ML,
)

ROOT = MODELS.parent
# Linear albedo, roughness, opacity. The less saturated shoulder is above the fill line.
FINISH = {
    "PET": ((0.49, 0.79, 0.86), 0.16, 0.64),
    "Rim": ((0.34, 0.56, 0.64), 0.19, 0.70),
    "Sleeve": ((0.90, 0.94, 0.95), 0.30, 1.0),
    "Marine": ((0.006, 0.115, 0.24), 0.36, 1.0),
    "Band": ((0.007, 0.22, 0.32), 0.32, 1.0),
    "Print": ((0.006, 0.115, 0.24), 0.36, 1.0),
}
SIDES = 64
FLUTES = 72
LABEL_Z = (61, 121)
# Turned profile, split at grooves so convex cooking cannot bridge a recess.
# At most three full circles per hull, below the convex mesh vertex budget.
# fmt: off
PROFILE = [
    (11, 31.2), (13, 31.63), (16, RADIUS),
    (19.5, RADIUS), (20.5, 31.4), (22.0, 29.8),
    (22.8, 29.8), (24.3, 31.4), (25.3, RADIUS),
    (28, RADIUS), (30.5, 31.42), (32, 30.05),
    (32.8, 30.05), (34.7, 31.28), (36, 31.4),
    (38, 31.32), (39.5, 30.9), (41.3, 29.45),
    (42.2, 29.45), (43.6, 30.9), (44.8, 31.13),
    (47.2, 31.13), (48.6, 30.72), (50.1, 29.35),
    (51.1, 29.35), (53.2, 31.18), (54.8, RADIUS),
    (57.6, RADIUS), (58.6, 31.5), (59.5, 31.1),
    (60.4, 31.1), (61, RADIUS), (121, RADIUS),
    (121.6, 31.1), (122.5, 31.1), (123.4, 31.5),
    (124.4, RADIUS), (128.0, RADIUS), (129, 31.38),
    (130.5, 29.88), (131.4, 29.88), (133.0, 31.38),
    (134, RADIUS), (139, RADIUS), (140.2, 31.42),
    (141.8, 29.98), (142.7, 29.98), (144.2, 31.25),
    (145.7, 31.51), (149, 31.41), (152, 31.02),
    (155, 30.27), (158, 29.14), (161, 27.48),
    (164, 25.25), (167, 22.18), (170, 18.77),
    (172, 16.66), (174, 15.02), (176, 14.02),
    (178, 13.55), (180, 13.45),
]
# fmt: on


def polar(r, angle, z):
    a = np.deg2rad(angle)
    return [r * np.cos(a), r * np.sin(a), z]


def solid(*rings):
    return [polar(r, a, z) for z, r in rings for a in np.arange(SIDES) * (360 / SIDES)]


def arc(start, end, inner, outer, z, height, slope=0, offset=0):
    return [
        polar(r, a + offset, z + h + slope * a)
        for a in (start, end)
        for r in (inner, outer)
        for h in (0, height)
    ]


def barrel():
    """Group adjacent segments only where the outside curve remains convex."""
    i = 0
    slopes = np.diff(PROFILE, axis=0)
    slopes = slopes[:, 1] / slopes[:, 0]
    while i < len(slopes):
        z = PROFILE[i][0]
        if z == LABEL_Z[0]:
            yield "barrel", "Sleeve", solid(*PROFILE[i : i + 2])
            i += 1
            continue
        end = i + 1
        if (
            end < len(slopes)
            and slopes[i] > slopes[end]
            and PROFILE[end][0] not in (LABEL_Z[0], 155)
        ):
            end += 1
        yield f"rib_{i}", "PET", solid(*PROFILE[i : end + 1])
        i = end


def bottle():
    # Eight lobes with a recessed centre. Only the flat toe arcs carry table loads.
    for i in range(8):
        foot = []
        for j in range(-4, 5):
            a = i * 45 + j * 360 / SIDES
            lift = 0.48 * max(abs(j) - 1, 0) ** 2
            foot.extend(
                polar(r, a, z)
                for r, z in (
                    (21.2, lift),
                    (27.8, lift),
                    (29.6, 1.5 + lift),
                    (30.7, 5.2 + 0.65 * lift),
                    (31.2, 11),
                )
            )
        yield f"foot_{i}", "PET", [*foot, [0, 0, 8], [0, 0, 11]]
    yield from barrel()
    # The bore stays open all the way down into the shoulder. A retained
    # tamper band sits on the neck bead, clear of the moving skirt.
    for i in range(48):
        a, b = i * 7.5, (i + 1) * 7.5
        wall = arc(a, b, 11.7, 13.45, 180, MOUTH - 180.4)
        wall += [polar(r, t, MOUTH) for t in (a, b) for r in (12.0, 13.15)]
        yield f"neck_{i}", "Rim", wall
        for name, finish, profile in (
            (
                "support",
                "Rim",
                [
                    (183.1, 13.45),
                    (184.4, 18.2),
                    (184.86, 18.7),
                    (185.92, 18.7),
                    (186.35, 18.2),
                    (186.35, 13.45),
                ],
            ),
            ("bead", "Rim", [(188.5, 13.45), (189.2, 15.4), (190.7, 15.4), (190.7, 13.45)]),
            (
                "seal",
                "Band",
                [
                    (190.7, 13.45),
                    (190.7, 18.75),
                    (191.45, 19.33),
                    (194.5, 19.33),
                    (195.0, 18.95),
                    (195.0, 13.45),
                ],
            ),
        ):
            yield f"{name}_{i}", finish, [polar(r, t, z) for t in (a, b) for z, r in profile]
    # A lug travels between two rising faces. The short back stop closes
    # the clockwise end and the interruption lets the lug lift out freely.
    z = CAP_BASE + LUG_BOTTOM
    for i in range(3):
        for j, a in enumerate(np.arange(-9, TRACK_END, 9)):
            for key, lower in (
                ("lower", z - RAIL_HEIGHT - 0.15),
                ("upper", z + LUG_HEIGHT + PLAY),
            ):
                yield (
                    f"{key}_{i}_{j}",
                    "Rim",
                    arc(a, a + 9, 13.3, 16.15, lower, RAIL_HEIGHT, RISE, 120 * i),
                )
        yield f"stop_{i}", "Rim", arc(-17, -9, 13.3, 16.15, z - 2, 5, 0, 120 * i)


def cap():
    # A hollow polyolefin shell. Each rib is integral to the wall, including
    # the runout at both ends. Its crest is the actual finger contact.
    for i in range(FLUTES):
        a = i * 360 / FLUTES
        points = arc(a - 180 / FLUTES, a + 180 / FLUTES, 18.0, 19.5, 0, 22.5)
        points += [polar(CAP_RADIUS, a + d, z) for d in (-0.59, 0.59) for z in (1.45, 21.15)]
        yield f"knurl_{i}", "Marine", points
    yield "crown_base", "Marine", solid((22.5, 19.5), (23.08, 19.48), (23.58, 19.27))
    yield "crown", "Print", solid((23.58, 19.27), (23.98, 18.82), (24.16, 18.16))
    for i in range(3):
        yield (
            f"lug_{i}",
            "Marine",
            arc(-LUG_HALF, LUG_HALF, 14.35, LUG_RADIUS, LUG_BOTTOM, LUG_HEIGHT, RISE, 120 * i),
        )


def convex(points):
    points = np.asarray(points)
    hull = ConvexHull(points)
    faces = hull.simplices.copy()
    a, b, c = points[faces].transpose(1, 0, 2)
    flip = (np.cross(b - a, c - a) * hull.equations[:, :3]).sum(1) < 0
    faces[flip] = faces[flip, ::-1]
    return points[hull.vertices], np.searchsorted(hull.vertices, faces)


def finish(stage, name, color, roughness, opacity):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.56 if opacity < 1 else 1.47)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    texture = Sdf.AssetPath(f"../textures/{TASK}.png")
    if name in ("Sleeve", "Print", "PET"):
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Color")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            reader.ConnectableAPI(), "result"
        )
        shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    if name in ("PET", "Rim"):
        # Diffuse transmission through the frosted wall with a glossy skin.
        # Avoid alpha sorting of the many touching, closed convex pieces.
        mdl = UsdShade.Shader.Define(stage, path + "/Frost")
        mdl.SetSourceAsset(Sdf.AssetPath("OmniSurface.mdl"), "mdl")
        mdl.SetSourceAssetSubIdentifier("OmniSurface", "mdl")
        mdl.CreateInput("thin_walled", Sdf.ValueTypeNames.Bool).Set(True)
        mdl.CreateInput("enable_diffuse_transmission", Sdf.ValueTypeNames.Bool).Set(True)
        mdl.CreateInput("diffuse_reflection_color", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(1) if name == "PET" else Gf.Vec3f(*color)
        )
        if name == "PET":
            mdl.CreateInput("diffuse_reflection_color_image", Sdf.ValueTypeNames.Asset).Set(
                texture
            )
        for field, value in (
            ("diffuse_reflection_weight", 0.76),
            ("subsurface_weight", 0.30),
            ("specular_reflection_roughness", 0.12),
            ("specular_reflection_ior", 1.56),
            ("coat_weight", 0.86),
            ("coat_roughness", 0.12),
        ):
            mdl.CreateInput(field, Sdf.ValueTypeNames.Float).Set(value)
        mat.CreateSurfaceOutput("mdl").ConnectToSource(
            mdl.CreateOutput("out", Sdf.ValueTypeNames.Token)
        )
    return mat


def print_uv(prim, points, faces, color):
    x, y, z = points[faces].transpose(2, 0, 1)
    if color != "Print":
        # Put the wrap seam on an actual meridian. Keep both triangles of
        # each strip inside the atlas, including those crossing atan2's cut.
        u = (np.arctan2(y, x) / (2 * np.pi) - 11 / SIDES + 0.5) % 1
        u = u[:, :1] + ((u - u[:, :1] + 0.5) % 1 - 0.5)
        u -= np.floor(u.mean(axis=1, keepdims=True))
        u = np.clip(u, 0, 1)
        if color == "PET":
            u = (TILE + 3 + u * (ATLAS[0] - TILE - 6)) / ATLAS[0]
            v = (z + 2) / 184 * (1 - LABEL / ATLAS[1])
        else:
            v = 1 - (LABEL_Z[1] - z) / np.ptp(LABEL_Z) * LABEL / ATLAS[1]
    else:
        # Top disc printed in the square below the sleeve, facing the robot camera.
        w = ATLAS[1] - LABEL
        u = (0.5 - x / 40) * w / ATLAS[0]
        v = (0.5 - y / 40) * w / ATLAS[1]
    uv = np.stack((u, v), axis=2).reshape(-1, 2)
    st = UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    )
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype("f")))


def normals(prim, points, faces, key):
    """Share rolled highlights across the individual convex hulls, keeping sharp end faces."""
    tri = points[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n = n.repeat(3, axis=0)
    xyz = tri.reshape(-1, 3)
    xy = xyz[:, :2]
    radial = xy / np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 1e-8)
    dot = (radial * n[:, :2]).sum(axis=1)
    length = np.linalg.norm(n[:, :2], axis=1)
    mask = np.abs(dot) > 0.96 * length
    n[mask, :2] = radial[mask] * (np.sign(dot) * length)[mask, None]
    if key.startswith("crown"):
        # Blend the two rolled sections up to the flat stamp.
        a = np.interp(
            xyz[mask, 2], [22.5, 23.08, 23.58, 23.98, 24.16], [0, 0.22, 0.63, 1.08, np.pi / 2]
        )
        n[mask, :2] = radial[mask] * np.cos(a[:, None])
        n[mask, 2] = np.sin(a)
    elif key.startswith("rib_"):
        z, r = np.array(PROFILE).T
        angles = np.arctan2(np.diff(r), np.diff(z))
        slope = np.r_[angles[0], (angles[1:] + angles[:-1]) / 2, angles[-1]]
        a = np.interp(xyz[mask, 2], z, slope)
        n[mask, :2] = radial[mask] * np.cos(a[:, None])
        n[mask, 2] = -np.sin(a)
    m = UsdGeom.Mesh(prim)
    m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(n.astype("f")))
    m.SetNormalsInterpolation("faceVarying")


def bottle_mass():
    """Thin PET tare and still water, integrated as horizontal discs and annuli.

    The 6 mm effective floor accounts for the punt. The 450 ml charge ends at
    the 155 mm shoulder seam. The rigid payload does not model slosh.
    """
    h, radius = np.array([(6, 27), *PROFILE]).T
    z = np.arange(6.05, 180, 0.1)
    r = np.interp(z, h, radius) - 0.32
    volume = np.pi * r**2 * 0.1
    # Trim the top slice at the specified fill volume in cubic mm.
    water = np.minimum(volume, np.maximum(WATER_ML * 1000 - np.cumsum(volume) + volume, 0))
    assert abs(z[water > 0][-1] - 155) < 1
    # 16 g formed wall, 4 g base and 5 g finish (including the retained band).
    area = r * np.hypot(0.1, np.gradient(r))
    mass = np.r_[water * 0.998e-6, 0.016 * area / area.sum(), 0.004, 0.005]
    height = np.r_[z, z, 5, 197] * 0.001
    radial_sq = np.r_[r**2 / 2, (r + 0.16) ** 2, 22**2, 14**2] * 1e-6
    centre = np.average(height, weights=mass)
    axial = mass @ radial_sq
    transverse = axial / 2 + mass @ (height - centre) ** 2
    return mass.sum(), centre, (transverse, transverse, axial)


def cap_mass(parts):
    """Integrate the actual hollow skirt, lugs, grip ribs and crown in PP at 910 kg/m3."""
    props = [
        trimesh.triangles.mass_properties(points[faces] * 0.001, density=910)
        for _, _, points, faces in parts
    ]
    mass = sum(p.mass for p in props)
    centre = sum(p.mass * p.center_mass for p in props) / mass
    diagonal = np.zeros(3)
    for p in props:
        d = p.center_mass - centre
        diagonal += np.diag(p.inertia) + p.mass * (d @ d - d**2)
    # Three-fold rotational symmetry puts the principal axis on the mould axis.
    return mass, centre[2], diagonal


def build(physics):
    stage = layer()
    if physics:
        table = stage.DefinePrim("/Table")
        table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
        physx(table, "ContactReport", "threshold", 0.0)
        grip = physics_material(stage, "/Grip", *GRIP)
        thread = physics_material(stage, "/Thread", *THREAD)
    else:
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        finishes = {k: finish(stage, k, *v) for k, v in FINISH.items()}
        artwork().save(ROOT / "textures" / f"{TASK}.png")
    base = ("" if physics else "/World") + "/Objects"
    UsdGeom.Xform.Define(stage, base)
    for i, (name, generator) in enumerate(zip(BODIES, (bottle, cap), strict=True)):
        parts = [(key, color, *convex(points)) for key, color, points in generator()]
        path = base + "/" + name
        obj = UsdGeom.Xform.Define(stage, path)
        pos = Gf.Vec3d(*(ORIGIN + [0, 0, (i * (CAP_BASE + 0.03) + 0.05) * 0.001]))
        if physics:
            obj.AddTranslateOp().Set(pos)
            body = obj.GetPrim()
            rb = UsdPhysics.RigidBodyAPI.Apply(body)
            rb.CreateRigidBodyEnabledAttr(True)
            rb.CreateKinematicEnabledAttr(False)
            mass, centre, diagonal = cap_mass(parts) if i else bottle_mass()
            assert abs(mass - MASSES[i]) < 1e-8
            api = UsdPhysics.MassAPI.Apply(body)
            api.CreateMassAttr(mass)
            api.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, centre))
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(*diagonal))
            api.CreatePrincipalAxesAttr(Gf.Quatf(1))
            physx(body, "RigidBody", "sleepThreshold", 0.0)
            physx(body, "ContactReport", "threshold", 0.0)
        else:
            obj.AddTransformOp().Set(Gf.Matrix4d(1).SetTranslateOnly(pos))
        for key, color, points, faces in parts:
            prim = mesh(stage, path + "/" + key, points, faces)
            if physics:
                UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
                physx(prim, "Collision", "contactOffset", 0.00025)
                physx(prim, "Collision", "restOffset", 0.0)
                smooth = key.startswith(("neck_", "lower_", "upper_", "stop_", "lug_", "crown"))
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    thread if smooth else grip, materialPurpose="physics"
                )
            else:
                if color in ("Sleeve", "Print", "PET"):
                    print_uv(prim, points, faces, color)
                if not key.startswith(("knurl_", "lug_", "lower_", "upper_", "stop_")):
                    normals(prim, points, faces, key)
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(finishes[color])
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
    cameras = [
        ("Detail", (0.755, 0.923, 1.225), (0.093, 0.46, 0.991), 26),
        ("Overview", (-0.48, 1.82, 1.66), (0.05, 0.36, 1.10), 23),
        ("Profile", (0.85, 0.82, 1.13), (0.065, 0.46, 0.994), 30),
        ("Threads", (0.296, 0.61, 1.073), (0.035, 0.46, 1.043), 32),
        ("Landing", (-0.07, 0.94, 1.12), (0.110, 0.46, 0.921), 28),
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
                "position": Gf.Vec3d(*cameras[0][1]),
                "target": Gf.Vec3d(*cameras[0][2]),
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
    build(True)
    build(False)
    scene()
