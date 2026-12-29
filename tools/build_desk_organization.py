"""Add a spring-loaded desk lamp switch (usd-core 24.5, mm)."""

import math

from build_bun_weighing import IVORY, orient, slab
from build_common import MODELS, box, layer, mm, physx, rigid, xform
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics, UsdShade

SWITCH = (-318, 467, 827.5)
PAD = (0.035, 0.085, 0.113)


def earcups(sim):
    # Match the original earcup cylinders with a finer rolling surface.
    # The low-resolution default collision tessellation rocks on the mat.
    n = 64
    for side in ("left", "right"):
        path = f"/over_ear_headphones/Colliders/hp_earcup_{side}"
        cup = UsdGeom.Mesh.Define(sim, path)
        pts = [
            Gf.Vec3f(0.036 * math.cos(a), 0.036 * math.sin(a), z)
            for z in (-0.019, 0.019)
            for a in (math.tau * i / n for i in range(n))
        ]
        faces = [list(reversed(range(n))), list(range(n, 2 * n))]
        for i in range(n):
            j = (i + 1) % n
            faces.append([i, j, n + j, n + i])
        cup.CreatePointsAttr(pts)
        cup.CreateFaceVertexCountsAttr([len(f) for f in faces])
        cup.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
        cup.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(pts))
        cup.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.MeshCollisionAPI.Apply(cup.GetPrim()).CreateApproximationAttr("convexHull")


def main():
    display, sim = layer(), layer()
    earcups(sim)
    display.SetDefaultPrim(UsdGeom.Xform.Define(display, "/World").GetPrim())
    UsdGeom.Xform.Define(display, "/World/Objects")
    grip = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    grip.CreateStaticFrictionAttr(0.8)
    grip.CreateDynamicFrictionAttr(0.7)
    grip.CreateRestitutionAttr(0)

    def fixture(name, center):
        view = xform(display, "/World/" + name, center)
        body = xform(sim, "/" + name, center)
        UsdPhysics.RigidBodyAPI.Apply(body).CreateKinematicEnabledAttr(True)
        physx(body, "ContactReport", "threshold", 0.0)
        return view, body

    stand, mount = fixture("SwitchBase", SWITCH)
    slab(stand, "base", (0, 0, 5), (69, 60, 10), 9, PAD)
    box(mount, "base", (0, 0, 5), (69, 60, 10), None)
    for i, sign in enumerate((-1, 1)):
        for label, center, size in [
            (f"side{i}", (sign * 26, 0, 15), (12, 43, 10)),
            (f"rail{i}", (0, sign * 24, 15), (64, 8, 10)),
        ]:
            slab(stand, label, center, size, 3, PAD, 1)
            box(mount, label, center, size, None)

    button = (SWITCH[0], SWITCH[1], SWITCH[2] + 25)
    cap = orient(xform(display, "/World/Objects/switch_key", button))
    slab(cap, "key", (0, 0, 0), (38, 38, 12), 6, IVORY)
    slab(cap, "bar", (0, 0, 6), (3, 13, 1), 1.4, PAD, 0.3)
    key = orient(xform(sim, "/switch_key", button))
    rigid(key, 0.018)
    physx(key, "ContactReport", "threshold", 0.0)
    box(key, "key", (0, 0, 0), (38, 38, 12), None)
    joint = UsdPhysics.PrismaticJoint.Define(sim, "/switch_travel")
    joint.CreateBody1Rel().SetTargets(["/switch_key"])
    joint.CreateLocalPos0Attr(Gf.Vec3f(mm(button)))
    joint.CreateAxisAttr("Z")
    joint.CreateLowerLimitAttr(-0.008)
    joint.CreateUpperLimitAttr(0.0)
    spring = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
    spring.CreateStiffnessAttr(340)
    spring.CreateDampingAttr(3)
    lamp = UsdLux.SphereLight.Define(display, "/World/Objects/led_light_bulb/Glow")
    lamp.AddTranslateOp().Set(mm((0, 0, 82)))
    lamp.CreateRadiusAttr(0.032)
    lamp.CreateColorAttr((1.0, 0.72, 0.4))
    lamp.CreateIntensityAttr(18000.0)
    bulb = display.OverridePrim(
        "/World/Objects/led_light_bulb/Model/Visual/_materials/Mat_BulbOpal/Principled_BSDF"
    )
    bulb.CreateAttribute("inputs:emissiveColor", Sdf.ValueTypeNames.Color3f, custom=False).Set(
        Gf.Vec3f(3.0, 2.1, 1.3)
    )
    display.GetRootLayer().Export(str(MODELS / "desk_organization.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.subLayerPaths = ["./real2sim_desk_tidy_physics.usdc"]
    out.Export(str(MODELS / "desk_organization_physics.usdc"))


if __name__ == "__main__":
    main()
