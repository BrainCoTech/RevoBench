"""Set the mass properties of the imported pail and mould its bail grip."""

import math

import numpy as np
from build_common import MODELS, physx
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

# The imported geometry is instanced at 225 mm per model unit.
SCALE = 0.225
GRIP_CENTER = np.array([-0.003, 0.070, -0.1025])
GRIP_RADIUS = 0.0085
GRIP_LENGTH = 0.074


def grip(link, collision):
    """A continuous polymer overmould around the middle of the existing wire."""
    path = link.GetPath().AppendChild("Grip")
    mesh = UsdGeom.Mesh.Define(link.GetStage(), path)
    n = 32
    h = GRIP_LENGTH / 2
    r = GRIP_RADIUS
    edge = 0.0015
    points = []
    rings = [(-h, r - edge), (edge - h, r), (h - edge, r), (h, r - edge)]
    for x, radius in rings:
        for i in range(n):
            a = math.tau * i / n
            p = GRIP_CENTER + [x, radius * math.cos(a), radius * math.sin(a)]
            points.append(Gf.Vec3f(*(p / SCALE).tolist()))
    faces = [list(reversed(range(n))), list(range(3 * n, 4 * n))]
    for j in range(3):
        for i in range(n):
            a, b = j * n + i, j * n + (i + 1) % n
            faces.append([a, b, b + n, a + n])
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([k for f in faces for k in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points))
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    else:
        mesh.CreateDisplayColorAttr([Gf.Vec3f(0.025, 0.035, 0.045)])


def colliders(body, model):
    """Cook the textured meshes themselves, retaining the open pail and bail."""
    stage = body.GetStage()
    cache = UsdGeom.XformCache()
    root = body.GetPath().AppendChild("collisions")
    stage.RemovePrim(root)
    UsdGeom.Xform.Define(stage, root)
    for source in Usd.PrimRange(model.GetChild("visuals")):
        if not source.IsA(UsdGeom.Mesh):
            continue
        path = source.GetPath().MakeRelativePath(model.GetChild("visuals").GetPath())
        shape = UsdGeom.Mesh.Define(stage, root.AppendPath(path))
        shape.AddTransformOp().Set(cache.ComputeRelativeTransform(source, model)[0])
        part = shape.GetPrim()
        for key in (
            "points",
            "faceVertexIndices",
            "faceVertexCounts",
            "extent",
            "subdivisionScheme",
        ):
            part.GetAttribute(key).Set(source.GetAttribute(key).Get())
        UsdPhysics.CollisionAPI.Apply(part).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(part).CreateApproximationAttr("convexDecomposition")
        part.AddAppliedSchema("PhysxConvexDecompositionCollisionAPI")
        for key, kind, value in (
            ("maxConvexHulls", Sdf.ValueTypeNames.Int, 96),
            ("hullVertexLimit", Sdf.ValueTypeNames.Int, 64),
            ("voxelResolution", Sdf.ValueTypeNames.Int, 4000000),
            ("errorPercentage", Sdf.ValueTypeNames.Float, 0.25),
            ("shrinkWrap", Sdf.ValueTypeNames.Bool, True),
        ):
            part.CreateAttribute("physxConvexDecompositionCollision:" + key, kind, False).Set(value)


def shell_moments(model):
    """Area-weighted first and second moments of the thin metal in SI units."""
    cache = UsdGeom.XformCache()
    area = 0.0
    first = np.zeros(3)
    second = np.zeros((3, 3))
    for part in Usd.PrimRange(model.GetChild("visuals")):
        if not part.IsA(UsdGeom.Mesh):
            continue
        frame = np.asarray(cache.ComputeRelativeTransform(part, model)[0])
        points = np.asarray(UsdGeom.Mesh(part).GetPointsAttr().Get())
        points = (points @ frame[:3, :3] + frame[3, :3]) * SCALE
        indices = np.asarray(UsdGeom.Mesh(part).GetFaceVertexIndicesAttr().Get())
        # The import has two material sides per face. Each side gets the
        # same weight in the normalized surface integral.
        for tri in points[indices.reshape(-1, 3)]:
            a, b, c = tri
            weight = np.linalg.norm(np.cross(b - a, c - a)) / 2
            area += weight
            first += weight * tri.mean(axis=0)
            second += weight * (tri.T @ tri + np.outer(tri.sum(0), tri.sum(0))) / 12
    return first / area, second / area


def mass_properties(body, model, handle):
    center, second = shell_moments(model)
    # A light 230 mm empty pail, 4 mm steel bail (~0.30 m) and a 16 g sleeve.
    mass = 0.029 if handle else 0.36
    if handle:
        sleeve = 0.016
        spread = np.diag([GRIP_LENGTH**2 / 12, GRIP_RADIUS**2 / 4, GRIP_RADIUS**2 / 4])
        moment = spread + np.outer(GRIP_CENTER, GRIP_CENTER)
        center = (mass * center + sleeve * GRIP_CENTER) / (mass + sleeve)
        second = (mass * second + sleeve * moment) / (mass + sleeve)
        mass += sleeve
    covariance = second - np.outer(center, center)
    inertia = mass * (np.trace(covariance) * np.eye(3) - covariance)
    values, axes = np.linalg.eigh(inertia)
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    x, y, z, w = Rotation.from_matrix(axes).as_quat().tolist()
    # The centre is in scaled USD coordinates. The inertia tensor is
    # already expressed in kg m^2 about that centre in the principal frame.
    api = UsdPhysics.MassAPI.Apply(body)
    api.CreateMassAttr().Set(float(mass))
    api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*(center / SCALE).tolist()))
    api.CreateDiagonalInertiaAttr().Set(Gf.Vec3f(*values.tolist()))
    api.CreatePrincipalAxesAttr().Set(Gf.Quatf(w, x, y, z))
    # Keep the hinge live during settling and use sub-millimetre contact
    # generation for the wire. The actual surfaces meet at zero offset.
    physx(body, "RigidBody", "sleepThreshold", 0.0)
    for part in Usd.PrimRange(body):
        if part.HasAPI(UsdPhysics.CollisionAPI):
            physx(part, "Collision", "restOffset", 0.0)
            physx(part, "Collision", "contactOffset", 0.00025)


def main():
    view = Usd.Stage.Open(str(MODELS / "bucket.usdc"))
    sim = Usd.Stage.Open(str(MODELS / "lift_bucket_physics.usdc"))
    for name in ("base", "link_0"):
        model = view.GetDefaultPrim().GetChild(name)
        body = sim.GetDefaultPrim().GetChild(name)
        handle = name == "link_0"
        if handle:
            grip(model, False)
            grip(body, True)
        colliders(body, model)
        mass_properties(body, model, handle)
    view.GetRootLayer().Save()
    sim.GetRootLayer().Save()


if __name__ == "__main__":
    main()
