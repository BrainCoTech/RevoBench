"""Build the concert instrument, bow, private PhysX layer and viewer cameras."""

import itertools

import numpy as np
import trimesh
from build_common import MODELS, layer, physx
from build_proposal_28_extract_l_piece import mesh, physics_material
from PIL import Image, ImageDraw
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from revobench.tabletop.concert_cello_motion import (
    ANCHOR,
    BRIDGE,
    FRAME,
    HAIR,
    PIN,
    RADII,
    SCALE,
    STRINGS,
    ready_bow,
    string,
)

TASK = "concert_cello"
EBONY = (0.016, 0.010, 0.009)
ROSEWOOD = (0.27, 0.046, 0.013)
MAPLE = (0.67, 0.36, 0.14)
SILVER = (0.59, 0.58, 0.56)
GOLD = (0.72, 0.42, 0.10)
IVORY = (0.91, 0.81, 0.60)
# Counter-curves, corners, upper and lower bouts. Heights from the bridge.
WIDTH = PchipInterpolator(
    [
        -350,
        -345,
        -327,
        -295,
        -245,
        -190,
        -140,
        -94,
        -53,
        -34,
        -26,
        -9,
        25,
        75,
        113,
        136,
        150,
        158,
        179,
        220,
        274,
        319,
        363,
        395,
        407,
        410,
    ],
    [
        21,
        66,
        125,
        179,
        211,
        220,
        215,
        198,
        173,
        161,
        163,
        143,
        123,
        117,
        121,
        132,
        143,
        139,
        147,
        163,
        171,
        161,
        138,
        95,
        55,
        19,
    ],
)


def ball(p, size):
    part = trimesh.creation.icosphere(subdivisions=2)
    part.vertices = part.vertices * size + p
    return part


def rod(a, b, radius, n=20):
    return trimesh.creation.cylinder(radius, segment=np.array([a, b]), sections=n)


def block(p, size):
    return trimesh.creation.box(size).apply_translation(p)


def hull(points):
    return trimesh.convex.convex_hull(np.array(points))


def quat(matrix):
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatf(w, x, y, z)


def wood_texture():
    """Varnish, fine longitudinal grain, purfling, and paired sound-hole silhouettes."""
    rng = np.random.default_rng(1007)
    h, w = 2048, 1152
    z, y = np.ogrid[412:-352:2048j, -222:222:1152j]
    edge = (WIDTH(z) - abs(y)) / np.sqrt(1 + WIDTH.derivative()(z) ** 2)
    grain = y * 4 + 0.27 * np.sin(z / 52) + 0.45 * np.sin(y / 17 + z / 120)
    value = 1 + 0.055 * np.sin(grain) + 0.034 * np.sin(2 * grain) + 0.04 * np.cos(y / 15)
    value += rng.normal(0, 0.015, (h, w)) - 0.25 * np.exp(-np.maximum(0, edge) / 13)
    value[(abs(edge - 5) < 0.6) | (abs(edge - 7) < 0.55)] *= 0.30
    color = value[:, :, None] * [201, 101, 38]
    panel = Image.fromarray(np.clip(color, 0, 255).astype("uint8"))
    draw = ImageDraw.Draw(panel)
    for side in (-1, 1):

        def uv(v, t, side=side):
            return ((222 + side * v) * (w - 1) / 444, (412 - t) * (h - 1) / 764)

        paths = [
            [
                (65, 85),
                (73, 90),
                (83, 85),
                (83, 64),
                (79, 35),
                (82, 5),
                (95, -21),
                (99, -35),
                (94, -47),
                (83, -45),
                (78, -36),
            ]
        ]
        for path in paths:
            from scipy.interpolate import CubicSpline

            curve = CubicSpline(np.arange(len(path)), path)
            t = np.linspace(0, len(path) - 1, 140)
            for j, (v, z0) in enumerate(curve(t)):
                x, b = uv(v, z0)
                width = 4 + 7 * np.sin(j / 139 * np.pi) ** 2
                draw.ellipse((x - width, b - width, x + width, b + width), (25, 9, 4))
            for v, z0, r in [(65, 85, 6), (78, -36, 7)]:
                x, b = uv(v, z0)
                draw.ellipse((x - r * 2.65, b - r * 2.65, x + r * 2.65, b + r * 2.65), (19, 7, 3))
        draw.polygon([uv(69, 17), uv(93, 23), uv(82, 15)], (27, 10, 5))
    panel.save(MODELS.parent / "textures" / f"{TASK}_spruce.png")


def varnish(stage):
    path = "/World/Looks/Spruce"
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Clearcoat")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.36)
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, path + "/Grain")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
        Sdf.AssetPath(f"../textures/{TASK}_spruce.png")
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


class Model:
    def __init__(self, physical):
        self.physical = physical
        self.stage = stage = layer()
        if physical:
            self.mats = {
                n: physics_material(stage, "/Materials/" + n, *friction)
                for n, friction in {
                    "grip": (0.95, 0.85),
                    "hair": (0.35, 0.28),
                    "wood": (0.52, 0.4),
                    "steel": (0.32, 0.25),
                }.items()
            }
        else:
            stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
            self.spruce = varnish(stage)
        self.base = ("" if physical else "/World") + "/Objects/"
        UsdGeom.Xform.Define(stage, self.base[:-1])

    def body(self, name, p, r=None, mass=None, center=None, inertia=None):
        if r is None:
            r = np.eye(3)
        self.path = self.base + name
        obj = UsdGeom.Xform.Define(self.stage, self.path)
        if not self.physical:
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = r, np.asarray(p) * 0.001
            obj.AddTransformOp().Set(Gf.Matrix4d(transform.T.tolist()))
            return
        obj.AddTranslateOp().Set(Gf.Vec3d(*(np.asarray(p) * 0.001)))
        obj.AddOrientOp().Set(quat(r))
        prim = obj.GetPrim()
        physx(prim, "ContactReport", "threshold", 0.0)
        if mass is not None:
            api = UsdPhysics.RigidBodyAPI.Apply(prim)
            api.CreateRigidBodyEnabledAttr(True)
            api.CreateKinematicEnabledAttr(False)
            api = UsdPhysics.MassAPI.Apply(prim)
            api.CreateMassAttr(mass)
            api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
            api.CreatePrincipalAxesAttr(Gf.Quatf(1))
            prim.CreateAttribute(
                "physxRigidBody:disableGravity", Sdf.ValueTypeNames.Bool, False
            ).Set(False)
            physx(prim, "RigidBody", "sleepThreshold", 0.0)

    def solid(self, name, item, color, mat="wood", capsule=None):
        path = self.path + "/" + name
        if self.physical and capsule:
            a, b, radius = capsule
            shape = UsdGeom.Capsule.Define(self.stage, path)
            shape.CreateRadiusAttr(radius * 0.001)
            shape.CreateHeightAttr(np.linalg.norm(b - a) * 0.001)
            shape.AddTranslateOp().Set(Gf.Vec3d(*((a + b) * 0.0005)))
            shape.AddOrientOp().Set(quat(trimesh.geometry.align_vectors([0, 0, 1], b - a)[:3, :3]))
            prim = shape.GetPrim()
        else:
            prim = mesh(self.stage, path, np.asarray(item.vertices), np.asarray(item.faces))
        if self.physical:
            if not capsule:
                UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
            physx(prim, "Collision", "contactOffset", 0.00025)
            physx(prim, "Collision", "restOffset", 0.0)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.mats[mat], materialPurpose="physics")
        elif color is None:
            st = (np.asarray(item.vertices)[:, 1:] + [222, 352]) / [444, 764]
            UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
            ).Set(Vt.Vec2fArray.FromNumpy(st.astype("f")))
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(self.spruce)
        else:
            UsdGeom.Mesh(prim).CreateDisplayColorAttr([color])

    def endpin(self):
        if not self.physical:
            return
        # World and endpin frames coincide at rest. Only the two bending
        # axes are compliant. The bow is not part of this joint.
        j = UsdPhysics.Joint.Define(self.stage, "/Socket")
        j.CreateBody1Rel().SetTargets([self.path])
        j.CreateLocalPos0Attr(Gf.Vec3f(*(ANCHOR * 0.001)))
        j.CreateLocalRot0Attr(quat(FRAME))
        j.CreateLocalPos1Attr(Gf.Vec3f(*(PIN * 0.001)))
        j.CreateLocalRot1Attr(Gf.Quatf(1))
        for axis in ("transX", "transY", "transZ", "rotZ"):
            lock = UsdPhysics.LimitAPI.Apply(j.GetPrim(), axis)
            lock.CreateLowAttr(1.0)
            lock.CreateHighAttr(-1.0)
        for axis in ("rotX", "rotY"):
            drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), axis)
            drive.CreateTypeAttr("force")
            drive.CreateStiffnessAttr(310.0)
            drive.CreateDampingAttr(5.8)
            drive.CreateTargetPositionAttr(0.0)
            drive.CreateTargetVelocityAttr(0.0)

    def build(self):
        add = self.solid
        self.body("floor", [0, 0, -25])
        if self.physical:
            add("floor", block([0, 0, 0], [5000, 5000, 50]), EBONY)
        self.body("pad", [*ANCHOR[:2], 0])
        add("rubber", rod([0, 0, 0], [0, 0, 8], 64, 48), EBONY, "grip")
        add("socket", rod([0, 0, 8], [0, 0, 9], 18), GOLD)
        self.body("cello", BRIDGE, FRAME, 3.15, [-0.062, 0, 0.078], [0.38, 0.35, 0.045])
        self.endpin()
        tip = PIN + [0, 0, 5 / FRAME[2, 2]]
        top = np.array([-76, 0, -342])
        pin = trimesh.creation.capsule(height=top[2] - tip[2], radius=5, count=[12, 24])
        pin.apply_translation((tip + top) / 2 - pin.bounds.mean(0))
        add("steel_pin", pin, SILVER, "steel", (tip, top, 5))
        add("button", rod([-76, 0, -371], [-76, 0, -342], 15), EBONY)
        self.resonator()
        self.fittings()
        self.bow()
        self.stage.GetRootLayer().Export(
            str(MODELS / (TASK + ("_physics" if self.physical else "") + ".usdc"))
        )

    def resonator(self):
        zs = np.unique(np.r_[WIDTH.x, np.arange(-345, 410, 18)])
        for i, (a, b) in enumerate(itertools.pairwise(zs)):

            def plate(x, bulge, a=a, b=b):
                points = []
                for z in (a, b):
                    amplitude = bulge * (1 - ((z - 30) / 380) ** 2)
                    for t in np.linspace(-1, 1, 21):
                        points.append([x + amplitude * (1 - t * t), t * WIDTH(z), z])
                    points.extend(
                        [[x - np.sign(bulge) * 5, sign * WIDTH(z), z] for sign in [-1, 1]]
                    )
                return hull(points)

            self.solid(f"spruce_{i}", plate(-21, 21), None)
            self.solid(f"back_{i}", plate(-142, -19), ROSEWOOD)
            sides = [
                [x, sign * (WIDTH(z) - 3), z]
                for x in (-26, -137)
                for z in (a, b)
                for sign in (-1, 1)
            ]
            self.solid(f"ribs_{i}", hull(sides), (0.30, 0.065, 0.017))

    def fittings(self):
        add = self.solid
        add(
            "heel",
            hull(
                [
                    [x, y, z]
                    for x, z in [(-125, 380), (32, 380), (46, 465), (14, 465)]
                    for y in (-23, 23)
                ]
            ),
            ROSEWOOD,
        )
        add(
            "neck",
            hull(
                [
                    [x + 16 * np.cos(t), w * np.sin(t), z]
                    for x, w, z in [(28, 21, 421), (36, 16, 701)]
                    for t in np.linspace(0, 2 * np.pi, 32, endpoint=False)
                ]
            ),
            ROSEWOOD,
        )
        board = []
        for z, w, height in [(110, 31, 76), (690, 16, 60)]:
            for v in np.linspace(-w, w, 25):
                board.append([height + np.sqrt(72**2 - v * v) - 72, v, z])
            board.extend([[height - 13, k * w, z] for k in (-1, 1)])
        add("fingerboard", hull(board), EBONY)
        add("nut", block([56, 0, 692], [10, 34, 4]), EBONY)
        add(
            "pegbox",
            hull(
                [
                    [x + dx, y, z]
                    for x, z in [(37, 689), (-5, 830)]
                    for dx in (-17, 17)
                    for y in (-17, 17)
                ]
            ),
            ROSEWOOD,
        )
        for i, side in enumerate([1, -1, 1, -1]):
            z = 719 + 29 * i
            x = 37 - (z - 689) * 0.30
            add(f"peg_{i}", rod([x, -side * 21, z], [x, side * 47, z], 5), EBONY)
            add(f"key_{i}", ball([x, side * 52, z], [16, 8, 12]), EBONY)
        add("scroll", ball([-5, 0, 844], [32, 24, 36]), ROSEWOOD)
        for side in [-1, 1]:
            for i in range(3):
                add(
                    f"volute_{side + 1}_{i}",
                    rod(
                        [-4, side * (15 + 5 * i), 847],
                        [-4, side * (20 + 5 * i), 847],
                        27 - 7 * i,
                        32,
                    ),
                    (0.39, 0.089, 0.02),
                )
        add(
            "tailpiece",
            hull(
                [
                    [x + dx, y, z]
                    for x, w, z in [(2, 11, -331), (37, 33, -137)]
                    for dx in (-7, 7)
                    for y in (-w, w)
                ]
            ),
            EBONY,
        )
        add("saddle", block([-11, 0, -337], [28, 31, 12]), EBONY)
        add("tailgut", rod([-76, 0, -355], [-2, 0, -330], 3), EBONY)
        for j, side in enumerate([-1, 1]):
            add(f"foot_{j}", block([3, 40 * side, 0], [9, 23, 12]), MAPLE)
            add(f"leg_{j}", rod([5, 40 * side, 0], [53, 18 * side, 0], 7), MAPLE)
            add(f"wing_{j}", rod([33, 27 * side, 0], [56, 39 * side, 0], 4), MAPLE)
        add(
            "bridge",
            hull(
                [
                    [x, y, z]
                    for z in (-2, 2)
                    for x, y in [
                        (47, -35),
                        (47, 35),
                        *[(85 + np.sqrt(46**2 - v**2) - 46, v) for v in np.linspace(-34, 34, 19)],
                    ]
                ]
            ),
            MAPLE,
        )
        for i, name in enumerate(STRINGS):
            a, b = string(i, 0), string(i, SCALE)
            radius = RADII[i]
            cap = trimesh.creation.capsule(
                height=np.linalg.norm(b - a), radius=radius, count=[10, 18]
            )
            cap.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], b - a))
            cap.apply_translation((a + b) / 2 - cap.bounds.mean(0))
            add("string_" + name, cap, SILVER, "steel", (a, b, radius))
            tail = np.array([45, b[1], -146])
            add("after_" + name, rod(tail, b, radius), SILVER, "steel")
            add("tuner_" + name, rod(tail - [5, 0, 0], tail + [7, 0, 0], 4), GOLD)
            z = 719 + 29 * i
            add(
                "winding_" + name,
                rod(a, [37 - (z - 689) * 0.30, (1 if i % 2 == 0 else -1) * 16, z], radius),
                SILVER,
            )

    def bow(self):
        self.body("cello_bow", *ready_bow(), 0.082, [-0.005, 0.174, 0], [0.0042, 0.000011, 0.0042])

        def part(name, geom, color, mat="grip"):
            self.solid(name, geom, color, mat)

        part("leather", rod([0, -52, 0], [0, 52, 0], 9.9, 32), EBONY)
        part("screw", rod([0, -72, 0], [0, -52, 0], 7), SILVER)
        part("button", rod([0, -75, 0], [0, -69, 0], 7.3), EBONY)
        part(
            "frog",
            hull(
                [[x, y, z] for x in (-26, 0) for y in (-49, 15) for z in (-6.5, 6.5)]
                + [[x, y, z] for x in (-23, -3) for y in (-46, 12) for z in (-9.5, 9.5)]
            ),
            EBONY,
        )
        part("ferrule", block([-18, 13, 0], [16, 4, 16]), SILVER)
        part("pearl", rod([-15, -21, -9.6], [-15, -21, 9.6], 4), IVORY)
        part("lappet", rod([0, 52, 0], [0, 79, 0], 6.7), GOLD)
        sections = np.linspace(78, 638, 13)
        for j, (a, b) in enumerate(itertools.pairwise(sections)):

            def point(y):
                return [-7 * np.sin((y - 78) * np.pi / 560), y, 0]

            part(f"pernambuco_{j}", rod(point(a), point(b), 5.6 - j * 0.22, 12), ROSEWOOD)
        part(
            "tip",
            hull(
                [
                    [x, y, z]
                    for x, y in [(3, 625), (3, 640), (-25, 635), (-25, 610)]
                    for z in (-7, 7)
                ]
            ),
            ROSEWOOD,
        )
        part("hair", block([1 - HAIR, 313, 0], [2, 598, 14]), IVORY, "hair")


def scene():
    stage = layer()
    root = UsdGeom.Xform.Define(stage, "/World").GetPrim()
    stage.SetDefaultPrim(root)
    stage.OverridePrim("/World/Table").SetActive(False)
    views = [
        ("Overview", [0.81, 3.11, 1.55], [-0.035, 0.31, 0.88], 19),
        ("Profile", [-2.45, 1.32, 1.32], [-0.06, 0.39, 0.90], 19),
        ("LeftFingering", [-0.37, 0.73, 1.53], [-0.254, 0.316, 1.398], 25),
        ("RightBowGrip", [0.01, 0.93, 0.88], [0.048, 0.538, 0.97], 24),
        ("BowString", [-0.255, 0.568, 1.142], [-0.157, 0.485, 0.91], 32),
    ]
    for name, eye, look, lens in views:
        camera = UsdGeom.Camera.Define(stage, "/World/" + name)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        camera.CreateFocalLengthAttr(lens)
        camera.CreateHorizontalApertureAttr(24)
        camera.CreateVerticalApertureAttr(15)
        camera.AddTransformOp().Set(
            Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*look), Gf.Vec3d(0, 0, 1)).GetInverse()
        )
    root_layer = Sdf.Layer.CreateAnonymous()
    root_layer.TransferContent(stage.GetRootLayer())
    root_layer.customLayerData = {
        "cameraSettings": {
            "Perspective": {"position": Gf.Vec3d(*views[0][1]), "target": Gf.Vec3d(*views[0][2])},
            "boundCamera": "/OmniverseKit_Persp",
        }
    }
    root_layer.GetPrimAtPath("/World").referenceList.explicitItems = [
        Sdf.Reference(f"../models/{n}.usdc") for n in ("studio", TASK)
    ]
    path = MODELS.parent / "scenes" / (TASK + ".usda")
    path.write_text(root_layer.ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    wood_texture()
    for physical in (False, True):
        Model(physical).build()
    scene()
