"""Build both lab stations. Dimensions in mm, densities in g/cm³.

The physics solids are also the optical surfaces. Hollow turnings use
radial sectors for PhysX and a continuous skin to avoid internal glass seams.
Run with python tools/build_pipetting.py. Label artwork is in the textures
directory. Bulk densities include voids inside sealed housings and handles.
"""

from math import pi

import numpy as np
import trimesh
from build_common import MODELS, layer, physx
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

T = Sdf.ValueTypeNames
GRIP = (0.95, 0.85)
GLASS = (0.32, 0.26)
MAT = (0.68, 0.55)
INK = (0.019, 0.035, 0.057)
STEEL = (0.45, 0.53, 0.58)
TEAL = (0.013, 0.25, 0.28)
IVORY = (0.79, 0.84, 0.86)
GOLD = (0.98, 0.43, 0.041)
CLEAR = (0.59, 0.86, 0.93)
WRAPS = {
    # Artwork, first and last axial position, azimuth of the front (rad).
    "Flask": ("insert_pipette_flask", 0, 135.8, 0.27),
    "Scale": ("insert_pipette_scale", 31, 70, 0.4),
    "Bulb": ("insert_pipette_bulb", 73, 130.4, 0.44),
    "Reagent": ("sop_lab_buffer", 0, 117, -0.38),
    "SampleTube": ("sop_lab_tube", 0, 116, -0.15),
    "Barrel": ("sop_lab_barrel", 24, 121, -0.04),
    "GraduatedTip": ("sop_lab_tip", -88, -44, 0.0),
}
PRINTS = {
    "Well": ("sop_lab_deck", 192, 128, -32),
    "Cap": ("sop_lab_push", 32, 32, 0),
    "Insert": ("sop_lab_sample_id", 32, 32, 0),
}


def marking(shape, mesh, name, material):
    # Print directly on the exterior. No offset decal meshes or collision gaps.
    image, low, high, azimuth = (PRINTS | WRAPS)[name]
    stage = mesh.GetPrim().GetStage()
    root = str(material.GetPath())
    uv = UsdShade.Shader.Define(stage, root + "/UV")
    uv.CreateIdAttr("UsdPrimvarReader_float2")
    uv.CreateInput("varname", T.String).Set("st")
    tex = UsdShade.Shader.Define(stage, root + "/Label")
    tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", T.Asset).Set(Sdf.AssetPath(f"../textures/{image}.png"))
    tex.CreateInput("sourceColorSpace", T.Token).Set("sRGB")
    tex.CreateInput("st", T.Float2).ConnectToSource(uv.CreateOutput("result", T.Float2))
    shader = UsdShade.Shader.Get(stage, root + "/Surface")
    shader.GetInput("diffuseColor").ConnectToSource(tex.CreateOutput("rgb", T.Float3))
    if name in WRAPS and name not in ("Barrel", "Scale", "Bulb"):
        shader.CreateInput("opacity", T.Float).ConnectToSource(tex.CreateOutput("a", T.Float))
    x, y, z = shape.triangles.transpose(2, 0, 1)
    nx, ny, nz = shape.face_normals.T
    if name in ("Scale", "Bulb"):
        x, z, nx = -z, x, -nz
    if name in PRINTS:
        u, t = 0.5 - x / low, 0.5 - (y - azimuth) / high
        inside = nz < 0.999
    else:
        u = np.unwrap(np.arctan2(-x, y) - azimuth, axis=1) / (2 * pi) + 0.5
        t = (z - low) / (high - low)
        inside = nx * x.mean(axis=1) + ny * y.mean(axis=1) <= 0
    u[inside], t[inside] = 0.02, 0.25
    st = np.column_stack([u.ravel(), t.ravel()])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", T.TexCoord2fArray, "faceVarying").Set(
        Vt.Vec2fArray.FromNumpy(st.astype("f"))
    )


def bench():
    stage = layer()
    table = Sdf.Layer.FindOrOpen(str(MODELS / "stack_blocks_physics.usdc"))
    Sdf.CopySpec(table, "/Table", stage.GetRootLayer(), "/Table")
    physx(stage.GetPrimAtPath("/Table"), "ContactReport", "threshold", 0.0)
    for p in stage.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            offsets(p)
    return stage


def offsets(p):
    physx(p, "Collision", "contactOffset", 0.00025)
    physx(p, "Collision", "restOffset", 0.0)


def collider(p, friction):
    UsdPhysics.CollisionAPI.Apply(p)
    offsets(p)
    if p.IsA(UsdGeom.Mesh):
        UsdPhysics.MeshCollisionAPI.Apply(p).CreateApproximationAttr("convexHull")
    name = "/LabSurfaces/f%d_%d" % tuple(round(v * 100) for v in friction)
    m = UsdShade.Material.Define(p.GetStage(), name)
    a = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
    a.CreateStaticFrictionAttr(friction[0])
    a.CreateDynamicFrictionAttr(friction[1])
    a.CreateRestitutionAttr(0.0)
    UsdShade.MaterialBindingAPI.Apply(p).Bind(m, materialPurpose="physics")


def finish(stage, key, color, roughness=0.32, metallic=0.0, opacity=1.0):
    path = "/Model/Looks/" + key
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("roughness", T.Float).Set(roughness)
    shader.CreateInput("metallic", T.Float).Set(metallic)
    if opacity < 1:
        shader.CreateInput("opacity", T.Float).Set(opacity)
        shader.CreateInput("ior", T.Float).Set(1.46 if key == "Borosilicate" else 1.23)
    shader.CreateInput("diffuseColor", T.Color3f).Set(color)
    mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", T.Token))
    return mat


def hull(v):
    return trimesh.convex.convex_hull(np.asarray(v))


def lathe(profile, n=64):
    # Radius and height, walking up the outside and down the bore.
    return trimesh.creation.revolve(np.asarray(profile), sections=n)


def disk(r, z0, z1, bevel=0, n=64):
    if not bevel:
        return lathe([(0, z0), (r, z0), (r, z1), (0, z1)], n)
    return lathe(
        [(0, z0), (r - bevel, z0), (r, z0 + bevel), (r, z1 - bevel),
         (r - bevel, z1), (0, z1)], n
    )


def block(x, y, z, w, d, h, corner=2, bevel=0.4):
    rings = []
    a = np.linspace(0, pi / 2, 7)
    for b, height in ((bevel, -h / 2), (0, -h / 2 + bevel),
                      (0, h / 2 - bevel), (bevel, h / 2)):
        for i in (-1, 1):
            for j in (-1, 1):
                for t in a:
                    rings.append((x + i * (w / 2 - corner + (corner - b) * np.cos(t)),
                                  y + j * (d / 2 - corner + (corner - b) * np.sin(t)), z + height))
    return hull(rings)


def mesh(stage, path, shape):
    m = UsdGeom.Mesh.Define(stage, path)
    v = Vt.Vec3fArray.FromNumpy((shape.vertices * 0.001).astype("f"))
    m.CreatePointsAttr(v)
    m.CreateFaceVertexCountsAttr(Vt.IntArray(len(shape.faces), 3))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(shape.faces.ravel().astype("i")))
    m.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(v))
    m.CreateSubdivisionSchemeAttr("none")
    return m


def transform(stage, path, origin):
    obj = UsdGeom.Xform.Define(stage, path)
    obj.AddTranslateOp().Set(Gf.Vec3d(*origin) / 1000)
    return obj.GetPrim()


def save(stage, name):
    stage.GetRootLayer().Export(str(MODELS / (name + ".usdc")))


class Part:
    def __init__(self, stage, path, origin, visual=None, parent="/Model", fixed=False):
        self.stage, self.path, self.parent = stage, path, parent
        self.body = transform(stage, path, origin)
        self.visual = visual or layer()
        if not visual:
            self.visual.SetDefaultPrim(UsdGeom.Xform.Define(self.visual, "/Model").GetPrim())
        rb = UsdPhysics.RigidBodyAPI.Apply(self.body)
        rb.CreateRigidBodyEnabledAttr(True)
        rb.CreateKinematicEnabledAttr(fixed)
        physx(self.body, "RigidBody", "sleepThreshold", 0.0)
        physx(self.body, "ContactReport", "threshold", 0.0)
        self.body.CreateAttribute("physxRigidBody:disableGravity", T.Bool, False).Set(False)
        if path.startswith(("/micropipette", "/pipette_stand", "/sample_tube", "/tube_", "/reagent")):
            # Resolve the table, three-point seat and plunger spring in the
            # same contact island without putting resting bodies to sleep.
            iterations = 64 if path == "/pipette_stand" else 16
            for key, value in (("Position", iterations), ("Velocity", 4)):
                self.body.CreateAttribute(
                    f"physxRigidBody:solver{key}IterationCount", T.Int, False
                ).Set(value)
        self.pieces = []

    def add(self, name, shape, material, density, friction=MAT, pieces=None):
        assert shape.is_volume, name
        m = mesh(self.visual, self.parent + "/" + name, shape)
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
        label = "Well" if name.startswith("Well") else name
        if label in WRAPS or label in PRINTS:
            marking(shape, m, label, material)
        # Average nearby faces only across shallow angles. A flat cut end
        # must not bias the normals of a long glass cylinder or a rubber rib.
        adjacent = shape.vertex_faces[shape.faces]
        adjacent_normals = shape.face_normals[adjacent]
        cosine = (adjacent_normals * shape.face_normals[:, None, None, :]).sum(axis=-1)
        weights = (adjacent >= 0) & (cosine > 0.8)
        normals = (adjacent_normals * weights[..., None]).sum(axis=2)
        normals /= np.linalg.norm(normals, axis=2, keepdims=True)
        m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype("f")))
        m.SetNormalsInterpolation("faceVarying")
        for i, piece in enumerate([shape] if pieces is None else pieces):
            part = name if pieces is None else f"{name}_{i:03}"
            collider(mesh(self.stage, self.path + "/" + part, piece).GetPrim(), friction)
        self.mass(shape, density)
        return m

    def mass(self, shape, density):
        shape = shape.copy().apply_scale(0.001)
        shape.density = 1000 * density
        self.pieces.append(shape)

    def done(self, filename=None):
        total = sum(s.mass for s in self.pieces)
        center = sum(s.mass * s.center_mass for s in self.pieces) / total
        inertia = sum(s.moment_inertia for s in self.pieces)
        for s in self.pieces:
            d = s.center_mass - center
            inertia += s.mass * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
        values, axes = np.linalg.eigh(inertia)
        axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
        q = Rotation.from_matrix(axes).as_quat()
        api = UsdPhysics.MassAPI.Apply(self.body)
        api.CreateMassAttr(total)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
        api.CreatePrincipalAxesAttr(Gf.Quatf(q[3], Gf.Vec3f(*q[:3])))
        print(self.path, round(total * 1000, 2), "g", (center * 1000).round(3))
        if filename:
            save(self.visual, filename)


def dropper(stage):
    part = Part(stage, "/pipette", (-321, 380, 860.15))
    v = part.visual
    glass = finish(v, "Glass", CLEAR, 0.13, opacity=0.27)
    grip = finish(v, "Silicone", INK, 0.42)
    band = finish(v, "Collar", GOLD, 0.29, 0.36)

    def along(shape):
        return shape.apply_transform(trimesh.transformations.rotation_matrix(pi / 2, [0, 1, 0]))

    part.add("Capillary", along(lathe([(0, 0), (1.2, 0), (1.7, 1), (2.2, 21), (0, 21)], 40)),
             glass, 1.86, GLASS)
    part.add("Shoulder", along(lathe([(0, 21), (2.2, 21), (6.8, 31), (0, 31)], 40)),
             glass, 1.52, GLASS)
    scale = finish(v, "Graduations", CLEAR, 0.28)
    part.add("Scale", along(disk(6.8, 31, 70)), scale, 1.38, GLASS)
    part.add("Ferrule", along(disk(6.8, 70, 73, 0.22, 48)), band, 1.65, GRIP)
    part.add("Bulb", along(lathe([(0, 73), (6.45, 73), (6.8, 73.55), (6.8, 124),
                                  (6.34, 126.6), (4.65, 128.9), (2.5, 130), (0, 130.4)], 32)),
             grip, 0.56, GRIP)
    part.done("insert_pipette_pipette")


def cradle(stage, scene):
    # The three rubber inserts are the actual working faces of the fixed bench rest.
    for name, x, y, z, dims in (
        ("Stand", -270, 380, 852.2, (50, 14, 2)),
        ("Rest0", -277, 388.5, 856.2, (30, 2.4, 5.8)),
        ("Rest2", -277, 371.5, 856.2, (30, 2.4, 5.8)),
    ):
        part = Part(stage, "/" + name, (x, y, z), fixed=True)
        box = UsdGeom.Cube.Define(stage, "/" + name + "/box0")
        box.CreateSizeAttr(1.0)
        box.AddScaleOp().Set(Gf.Vec3f(*dims) / 1000)
        collider(box.GetPrim(), MAT)
        part.mass(trimesh.creation.box(dims), 1.13)
        obj = scene.GetPrimAtPath("/World/Objects/" + name)
        obj.GetAttribute("xformOp:translate").Set(Gf.Vec3d(x, y, z) / 1000)
        obj.GetAttribute("xformOp:scale").Set(Gf.Vec3f(*dims) / 1000)
        obj.GetAttribute("primvars:displayColor").Set([INK])
        v = part.visual
        metal = finish(v, "Satin", STEEL, 0.29, 0.73)
        navy = finish(v, "Enamel", (0.024, 0.088, 0.106), 0.27, 0.3)
        rubber = finish(v, "Rubber", INK, 0.49)
        if name == "Stand":
            part.add("Foot", block(-8, 0, -28.5, 68, 58, 2.4, 6), rubber, 1.14)
            part.add("Base", block(-8, 0, -23.3, 69, 59, 8, 6.5, 1), metal, 2.7)
            part.add("Riser", block(-9, 0, -11.6, 63, 49, 15.4, 5, 1), navy, 1.23)
            part.add("Deck", block(-9, 0, -2.45, 68, 49, 2.9, 5), metal, 2.7)
        else:
            sign = 1 if name == "Rest0" else -1
            part.add("Cheek", block(0, sign * 4.5, -1, 35, 6.6, 8, 2.5), navy, 1.26)
        model = UsdGeom.Xform.Define(scene, obj.GetPath().AppendChild("Housing"))
        UsdGeom.XformCommonAPI(model).SetScale(Gf.Vec3f(*(1000 / np.array(dims))))
        filename = "insert_pipette_" + name.lower()
        part.done(filename)
        model.GetPrim().GetReferences().SetReferences([Sdf.Reference("../models/" + filename + ".usdc")])


def insertion():
    stage = bench()
    file = MODELS.parent / "scenes/insert_pipette.usda"
    scene = Usd.Stage.Open(str(file))
    scene.GetPrimAtPath("/World/Objects/pipette").GetAttribute("xformOp:translate").Set(
        Gf.Vec3d(-0.321, 0.38, 0.86015)
    )
    dropper(stage)
    flask(stage)
    cradle(stage, scene)
    file.write_text(scene.GetRootLayer().ExportToString().rstrip() + "\n", encoding="utf8", newline="\n")
    save(stage, "insert_pipette_physics")


def sectors(profile, n, center):
    # A convex polygon in the radial section sweeps one convex cell per chord.
    rz = np.array(profile)
    angle = np.arange(n + 1) * 2 * pi / n
    x, y = np.cos(angle), np.sin(angle)
    rings = np.stack([np.outer(x, rz[:, 0]), np.outer(y, rz[:, 0]),
                      np.tile(rz[:, 1], (n + 1, 1))], axis=2)
    cell = hull(rings[:2].reshape(-1, 3))
    for a in angle[:-1]:
        yield cell.copy().apply_transform(
            trimesh.transformations.rotation_matrix(a, [0, 0, 1])
        ).apply_translation(center)


def shell(part, name, profile, mat, density, friction=GLASS, n=40, center=(0, 0, 0)):
    skin = lathe([*profile, profile[0]], n).apply_translation(center)
    pieces = list(sectors(profile, n, center))
    assert np.isclose(skin.volume, sum(p.volume for p in pieces), rtol=1e-5), name
    return part.add(name, skin, mat, density, friction, pieces)


def plunger(stage):
    origin = (300, 510, 924.55)
    transform(stage, "/micropipette", origin)
    v = layer()
    v.SetDefaultPrim(UsdGeom.Xform.Define(v, "/Model").GetPrim())
    transform(v, "/Model/body", (0, 0, 0))
    transform(v, "/Model/plunger_button", (0, 0, 138))
    body = Part(stage, "/micropipette/body", (0, 0, 0), v, "/Model/body")
    button = Part(stage, "/micropipette/plunger_button", (0, 0, 138), v, "/Model/plunger_button")
    ivory = finish(v, "Porcelain", IVORY, 0.29)
    ink = finish(v, "Grip", INK, 0.44)
    teal = finish(v, "Enamel", TEAL, 0.26)
    steel = finish(v, "Steel", STEEL, 0.24, 0.79)
    gold = finish(v, "Eject", GOLD, 0.28)
    glass = finish(v, "Clear", CLEAR, 0.18, opacity=0.28)
    water = finish(v, "Indicator", (0.025, 0.42, 0.64), 0.11, opacity=0.6)
    # The dry training tip has a sealed indicator slug. The slug and the tube
    # fill are weighed as water and have no independently actuated level.
    shell(body, "GraduatedTip", [(0.85, -88), (5.6, -44), (4.8, -44), (0.46, -88)],
          glass, 0.91, n=32)
    body.add("tip_liquid", lathe([(0, -82), (0.96, -82), (2.59011, -63), (0, -63)], 32),
             water, 1.0, GLASS)
    body.add("Adapter", disk(6.8, -44, -40, 0.7, 48), ink, 1.16, GLASS)
    body.add("Nozzle", lathe([(0, -40), (7.5, -40), (8, -39.3), (9.8, -14),
                             (9.8, -11), (0, -11)], 48), steel, 1.65, GLASS)
    body.add("EjectorSleeve", disk(11.5, -11, 0, 0.7, 48), ivory, 1.05, GLASS)
    body.add("Seat", disk(21.8, 0, 4, n=32), ink, 1.05, GLASS)
    body.add("Collar", disk(21.8, 4, 13, 0.7, 48), teal, 1.03, GLASS)
    body.add("Trim", disk(20.6, 13, 14.8, 0.32, 48), steel, 1.69)
    body.add("LowerGrip", lathe([(0, 14.8), (19.4, 14.8), (17.5, 24), (0, 24)]),
             ivory, 0.68, GRIP)
    barrel = finish(v, "Window", IVORY, 0.32)
    vessel(body, "Barrel", [(0, 24), (17.5, 24), (17.5, 116)], [
        ([(17.5, 116), (17.5, 121)], [(7, 116), (7, 121)]),
    ], barrel, n=48, density=0.66, friction=GRIP)
    shell(body, "Seal", [(17.5, 121), (17.5, 123), (7, 123), (7, 121)], ink, 1.05, GRIP, n=32)
    shell(body, "Head", [(17.5, 123), (17.5, 129), (16.5, 132), (14.8, 133),
                         (7, 133), (7, 123)], teal, 0.92, GRIP, n=32)
    # The cantilever curves over the top of the index finger, behind the push rod.
    body.add("FingerRest", block(-26.5, -6, 135.7, 26, 12, 5.4, 4.5, 1.4), ivory, 1.02, GRIP)
    heel = block(-17.5, -6, 131, 8, 12, 7, 3.9, 1.3)
    body.add("Heel", heel, ivory, 1.02, GRIP)
    hook = block(0, 0, 0, 14, 11, 5.3, 4, 1.6)
    hook.apply_transform(trimesh.transformations.rotation_matrix(-0.61, [0, 1, 0]))
    body.add("Hook", hook.apply_translation([-42, -6, 132.6]), teal, 1.03, GRIP)
    body.add("Eject", block(-19.4, 2.4, 129.7, 8.2, 8.2, 9, 4, 1.6), gold, 1.02)
    body.done()
    button.add("Rod", disk(6.5, -6, 10, 0.25, 48), steel, 1.86)
    button.add("Skirt", disk(15.6, 10, 12, 0.55, 48), ink, 1.14, GRIP)
    push = finish(v, "Push", TEAL, 0.31)
    button.add("Cap", lathe([(0, 12), (15.4, 12), (16, 12.7), (16, 19.5),
                              (15, 21.2), (13, 22), (0, 22)], 40), push, 1.04, GRIP)
    button.done("sop_lab_micropipette")
    joint = UsdPhysics.PrismaticJoint.Define(stage, "/micropipette/plunger_joint")
    joint.CreateBody0Rel().SetTargets([body.path])
    joint.CreateBody1Rel().SetTargets([button.path])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, 0.138))
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(-0.014)
    joint.CreateUpperLimitAttr(0)
    spring = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    spring.CreateStiffnessAttr(180)
    spring.CreateDampingAttr(10)
    spring.CreateTargetPositionAttr(0)
    spring.CreateTargetVelocityAttr(0)


def lab_hand():
    # The stock rigid palm permits 1.7 mm of overlap before resisting a load.
    # Seat the barrel on the physical skin. Never change the compliant DIP pads.
    hand = layer()
    base = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    palm = base.GetPrimAtPath("/revotron_bimanual/right_hand_base_link")
    for p in Usd.PrimRange(palm):
        if p.GetAttribute("physxCollision:restOffset").Get() == np.float32(-0.0017):
            q = hand.OverridePrim(p.GetPath())
            q.CreateAttribute("physxCollision:restOffset", T.Float, False).Set(0)
            q.CreateAttribute("physxCollision:contactOffset", T.Float, False).Set(0.00025)
    output = Sdf.Layer.CreateAnonymous()
    output.TransferContent(hand.GetRootLayer())
    output.subLayerPaths = ["./tabletop_revotron_physics.usdc"]
    output.Export(str(MODELS / "sop_lab_revotron_physics.usdc"))


def pipetting():
    lab_hand()
    stage = bench()
    vial(stage)
    rack(stage)
    tube(stage)
    dock(stage)
    plunger(stage)
    save(stage, "sop_lab_pipetting_physics")


def vessel(part, name, foot, sections, mat, n=40, density=2.23, friction=GLASS):
    # Each section gives the outside contour, then the inside contour, bottom up.
    outer = list(foot[1:])
    inner, pieces = [], [lathe([*foot, (0, foot[-1][1])], n)]
    for outside, bore in sections:
        assert outer[-1] == outside[0] and (not inner or inner[-1] == bore[0])
        outer.extend(outside[1:])
        inner.extend(bore[bool(inner):])
        pieces.extend(sectors(outside + bore[::-1], n, (0, 0, 0)))
    skin = lathe([foot[0], *outer, *inner[::-1], (0, inner[0][1])], n)
    assert np.isclose(sum(s.volume for s in pieces), skin.volume, rtol=1e-5)
    return part.add(name, skin, mat, density, friction, pieces)


def flask(stage):
    part = Part(stage, "/glassware", (-80, 550, 822.5))
    v = part.visual
    clear = finish(v, "Borosilicate", CLEAR, 0.09, opacity=0.16)
    solution = finish(v, "Buffer", (0.018, 0.34, 0.45), 0.11, opacity=0.54)
    vessel(part, "Flask", [(0, 0), (44, 0), (48, 0.7), (50, 2), (51, 4)], [
        ([(51, 4), (51.3, 7), (51, 10)], [(48.1, 4), (48.6, 10)]),
        ([(51, 10), (25.8, 94)], [(48.6, 10), (23.4, 94)]),
        ([(25.8, 94), (23.8, 103)], [(23.4, 94), (21.4, 103)]),
        ([(23.8, 103), (23.8, 129)], [(21.4, 103), (21.4, 129)]),
        ([(23.8, 129), (25.5, 130.1), (26.2, 131.6), (26.2, 133.1),
          (25.5, 134.7), (24, 135.8)], [(21.4, 129), (21.4, 133.9), (22, 135.1),
                                         (23, 135.8)]),
    ], clear, n=48)
    part.add("Solution", lathe([(0, 4), (48, 4), (48.5, 10), (43.4, 27),
                                  (42.8, 27.4), (0, 27.4)], 48), solution, 1.0, GLASS)
    part.done("insert_pipette_glassware")


def dock(stage):
    part = Part(stage, "/pipette_stand", (300, 510, 822.5))
    v = part.visual
    white = finish(v, "Ivory", IVORY)
    navy = finish(v, "Enamel", (0.018, 0.091, 0.116), 0.28, 0.3)
    steel = finish(v, "Satin", STEEL, 0.27, 0.74)
    black = finish(v, "Foot", INK, 0.5)
    part.add("Foot", block(0, 0, 1, 100, 100, 2, 10, 0), black, 1.12)
    part.add("Base", block(0, 0, 5, 104, 104, 6, 12, 1.2), steel, 2.7)
    part.add("Plinth", block(0, 0, 9, 100, 100, 2, 10), navy, 1.08)
    part.add("Socket", disk(36, 10, 12, 0.65, 48), steel, 2.7)
    for i, x in enumerate((-25, 25)):
        for key, r, a, b, mat in (("Shoe", 9.5, 12, 19, navy), ("Support", 7, 19, 89, steel),
                                   ("Socket", 8.2, 89, 94, navy)):
            shape = disk(r, a, b, 0.7, 32).apply_translation((x, 0, 0))
            part.add(key + str(i), shape, mat, 2.7 if key == "Support" else 1.12)
    shell(part, "Column", [(30, 94), (31, 95), (31, 99), (30, 100),
                           (16.5, 100), (16.5, 94)], white, 1.12)
    # Three rounded buttons give the flat tool shoulder a determinate seat.
    # The rings around the outside only guide the collar during insertion.
    shell(part, "Cushion", [(29, 100), (29, 102), (23.7, 102), (23.7, 100)],
          black, 1.1, MAT, n=32)
    for i in range(3):
        angle = i * 2 * pi / 3
        stud = lathe([(0, 100), (2.25, 100), (2.25, 100.4), (2, 101),
                      (1.4, 101.6), (0.75, 101.9), (0, 102)], 16)
        stud.apply_translation([19.2 * np.sin(angle), 19.2 * np.cos(angle), 0])
        part.add(f"Pad{i}", stud, black, 1.1)
    shell(part, "Rim", [(29, 102), (30, 103), (30, 112), (29, 113), (23.7, 113),
                        (23.7, 102)], navy, 1.25)
    shell(part, "Lip", [(29, 113), (29, 114.6), (27.8, 116), (24.6, 116),
                        (23.7, 115), (23.7, 113)], steel, 2.7)
    part.done("sop_lab_pipette_stand")


def flutes(part, count, r, z, width, height, mat):
    rib = block(r, 0, z, 1.1, width, height, 0.5, 0.23)
    for i in range(count):
        turn = trimesh.transformations.rotation_matrix(i * 2 * pi / count, [0, 0, 1])
        part.add(f"Flute{i}", rib.copy().apply_transform(turn), mat, 0.92, GRIP)


def vial(stage):
    part = Part(stage, "/reagent_vial", (-140, 630, 822.5))
    v = part.visual
    brown = finish(v, "Amber", (0.23, 0.052, 0.008), 0.16, opacity=0.56)
    blue = finish(v, "Closure", (0.011, 0.085, 0.32), 0.32)
    rim = finish(v, "Lip", (0.75, 0.34, 0.05), 0.18, opacity=0.65)
    water = finish(v, "Liquid", (0.33, 0.085, 0.01), 0.17, opacity=0.55)
    boot = finish(v, "Boot", INK, 0.48)
    part.add("Boot", disk(32, 0, 1.4, n=24), boot, 1.14, MAT)
    vessel(part, "Reagent", [(0, 1.4), (32, 1.4), (34, 2.2), (35, 4)], [
        ([(35, 4), (35, 79), (34.4, 81.5), (33, 83)], [(32.4, 4), (32.4, 83)]),
        ([(33, 83), (22, 93)], [(32.4, 83), (19.5, 93)]),
        ([(22, 93), (22, 101)], [(19.5, 93), (19.5, 101)]),
    ], brown)
    part.add("Buffer", lathe([(0, 4), (32.3, 4), (32.3, 79), (31.7, 80), (0, 80)], 40),
             water, 1.0, GLASS)
    # Open-centre screw closure. The narrow tip can enter the vial without
    # intersecting a solid cap, label, guide or hidden end face.
    for i in range(2):
        z = 94 + 3.5 * i
        shell(part, f"Thread{i}", [(22, z), (23.5, z + 0.7), (23.5, z + 1.5),
                                   (22, z + 2.1)], rim, 2.23)
    shell(part, "Closure", [(24, 101), (26, 102), (26, 114), (25, 115.5),
                            (19, 115.5), (18, 114.5), (18, 101)], blue, 0.92, GRIP)
    flutes(part, 48, 26.28, 108, 1.9, 11.8, blue)
    part.done("sop_lab_reagent_vial")


def tube(stage):
    transform(stage, "/sample_tube", (20, 490, 830.55))
    v = layer()
    v.SetDefaultPrim(UsdGeom.Xform.Define(v, "/Model").GetPrim())
    transform(v, "/Model/body", (0, 0, 0))
    part = Part(stage, "/sample_tube/body", (0, 0, 0), v, "/Model/body")
    clear = finish(v, "Tube", CLEAR, 0.16, opacity=0.22)
    water = finish(v, "Sample", (0.079, 0.52, 0.57), 0.19, opacity=0.68)
    vessel(part, "SampleTube", [(0, 0), (13.8, 0), (15.4, 0.7), (16, 2.8)], [
        ([(16, 2.8), (16, 100)], [(14.6, 2.8), (14.6, 100)]),
    ], clear, density=1.05)
    neck = finish(v, "Thread", IVORY, 0.37)
    shell(part, "Neck", [(16, 100), (17, 101), (17, 114), (14.6, 114),
                         (14.6, 100)], neck, 1.05)
    seal = finish(v, "Seal", STEEL, 0.27, 0.51)
    part.add("Septum", disk(17, 114, 116, n=32), seal, 1.06)
    part.add("liquid", disk(14.5, 2.8, 55.8, 0.4, 48), water, 1.0, GLASS)
    part.done("sop_lab_sample_tube")
    cap = Part(stage, "/tube_cap", (20, 490, 946.6))
    v = cap.visual
    blue = finish(v, "Cap", TEAL, 0.32)
    white = finish(v, "Insert", IVORY, 0.4)
    band = finish(v, "Band", GOLD, 0.34)
    shell(cap, "Skirt", [(19.4, -8), (20, -7.4), (20, 1), (17.5, 1),
                          (17.5, -8)], blue, 0.93, GRIP)
    cap.add("Gasket", disk(14, 0, 1, n=16), white, 1.13, MAT)
    cap.add("Stopper", disk(20, 1, 3, 0.4, 48), band, 0.94)
    shell(cap, "Sleeve", [(20, 3), (20, 25), (19, 26), (17.2, 26), (17.2, 3)],
          blue, 0.93, GRIP)
    cap.add("Lid", disk(19, 26, 28.5, 0.6, 48), blue, 0.94)
    sticker = finish(v, "SampleID", IVORY, 0.4)
    cap.add("Insert", disk(15.9, 28.5, 28.9, n=48), sticker, 1.04)
    flutes(cap, 40, 20.26, 14.3, 1.7, 20.9, blue)
    cap.done("sop_lab_tube_cap")


def rack(stage):
    part = Part(stage, "/tube_rack", (20, 490, 822.5))
    v = part.visual
    navy = finish(v, "Enamel", (0.015, 0.104, 0.136), 0.31, 0.19)
    steel = finish(v, "Satin", STEEL, 0.29, 0.67)
    rubber = finish(v, "Foot", INK, 0.53)
    white = finish(v, "Polymer", IVORY)
    deck = finish(v, "Deck", IVORY, 0.28)
    gold = finish(v, "Index", GOLD, 0.29)
    part.add("Foot", block(0, -32, 1, 204, 137, 2, 8), rubber, 1.13)
    part.add("Base", block(0, -32, 5, 208, 141, 6, 9, 0.9), navy, 1.24)
    for i, (x, y) in enumerate(((-92, 28), (92, 28), (-92, -92), (92, -92))):
        for name, r, low, high, mat in (("Ferrule", 8, 8, 12, navy), ("Post", 5.5, 12, 54, steel),
                                         ("Sleeve", 7, 54, 58, navy)):
            shape = disk(r, low, high, 0.5, 32).apply_translation([x, y, 0])
            part.add(name + str(i), shape, mat, 2.7 if name == "Post" else 1.21)
    # Each well has a real through bore with a 1 mm lead-in. Four straight
    # edge rails finish the rectangular grid outside the bored cells.
    angles = np.arange(25) * pi / 12
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    outer = unit * (32 / np.max(abs(unit), axis=1, keepdims=True))
    for slot in range(6):
        x, y = (slot % 3 - 1) * 64, -(slot // 3) * 64
        for i in range(24):
            points = []
            for j in (i, i + 1):
                points.extend([(*outer[j], 58), (*outer[j], 66)])
                for r, z in [(21, 58), (20, 59), (20, 65), (21, 66)]:
                    points.append((*(r * unit[j]), z))
            shape = hull(points).apply_translation([x, y, 0])
            part.add(f"Well{slot}_{i}", shape, deck, 1.12)
        mat = gold if slot == 1 else navy
        shell(part, f"Index{slot}", [(23.7, 66), (23.7, 66.6), (23, 67.3),
                                    (21.5, 67.3), (21, 66.6), (21, 66)],
              mat, 1.08, MAT, 24, (x, y, 0))
    for i, sign in enumerate((-1, 1)):
        part.add(f"Side{i}", block(99 * sign, -32, 62, 6, 128, 8, 2), white, 1.12)
        part.add(f"Edge{i}", block(0, -32 + 67 * sign, 62, 204, 6, 8, 2.9), navy, 1.2)
    part.done("sop_lab_tube_rack")


if __name__ == "__main__":
    insertion()
    pipetting()
