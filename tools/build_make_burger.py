"""Generate the tabletop burger display and PhysX layers. Dimensions are in mm."""

import numpy as np
import trimesh
from build_bun_weighing import hull, object_pair
from build_common import MODELS, collision, layer, xform
from burger_food import food
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

TABLE = 822.5
# Name, nominal radius, height, bulk density (kg/m³), plate center.
LAYERS = (
    ("bottom_bun", 40, 22, 320, 188, 353),
    ("patty", 40, 21, 860, -188, 353),
    ("cheese", 39, 12, 990, 215, 505),
    ("tomato", 37, 15, 960, -215, 505),
    ("lettuce", 40, 15, 280, 176, 655),
    ("top_bun", 40, 30, 310, -176, 655),
)

# Glazed stoneware. The recessed plate and its raised lip share one collision surface.
IVORY = (0.92, 0.855, 0.733)
JADE = (0.36, 0.66, 0.613)
BLUE = (0.43, 0.64, 0.8)
INK = (0.038, 0.145, 0.20)


def ingredient(body, surface, hulls, density):
    # Integrate the closed skin once, independent of overlap between convex parts.
    solid = trimesh.Trimesh(*surface, process=False)
    solid.density = density
    moments, axes = np.linalg.eigh(solid.moment_inertia)
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    x, y, z, w = Rotation.from_matrix(axes).as_quat()
    mass = UsdPhysics.MassAPI(body)
    mass.GetMassAttr().Set(solid.mass)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*solid.center_mass))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))

    for i, points in enumerate(hulls):
        # Qhull gives outward plane normals but unordered triangle windings.
        shell = ConvexHull(points)
        faces = shell.simplices.copy()
        a, b, c = points[faces].transpose(1, 0, 2).astype(float)
        flip = (np.cross(b - a, c - a) * shell.equations[:, :3]).sum(axis=1) < 0
        faces[flip] = faces[flip, ::-1]
        used, indices = np.unique(faces.ravel(), return_inverse=True)
        name = "shape" if i == 0 else f"edge_{i}"
        part = UsdGeom.Mesh.Define(body.GetStage(), body.GetPath().AppendChild(name))
        part.CreateSubdivisionSchemeAttr("none")
        part.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points[used]))
        part.CreateFaceVertexCountsAttr(Vt.IntArray(len(faces), 3))
        part.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype("i")))
        prim = part.GetPrim()
        collision(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        prim.AddAppliedSchema("PhysxConvexHullCollisionAPI")
        prim.CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, custom=False
        ).Set(255)


def plate(view, sim, name, x, y, r, h, glaze):
    pos = (x, y, TABLE)
    dish = xform(view, "/World/Dishes/" + name, pos)
    support = xform(sim, "/" + name, pos)
    profile = [
        (r - 20, 0),
        (r - 18, 1),
        (r - 18, 2),
        (r - 7, h - 4),
        (r, h),
        (r, h + 2),
        (r - 1, h + 3),
        (r - 3, h + 3),
        (r - 6, h + 2),
        (r - 12, h),
        (r - 14, h),
        (r - 15, h),
    ]
    base = hull(support, "base", profile, None)
    UsdPhysics.MeshCollisionAPI(base).GetApproximationAttr().Set("none")
    mesh = hull(dish, "glaze", profile, glaze, 80)
    colors = [glaze]
    for edge in range(len(profile) - 1):
        colors.extend([INK if edge in (6, 10) else glaze] * 80)
    mesh.GetDisplayColorPrimvar().SetInterpolation("uniform")
    mesh.GetDisplayColorPrimvar().Set(colors + [glaze])


def main():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    mat = UsdPhysics.MaterialAPI.Apply(UsdShade.Material.Define(sim, "/Guide").GetPrim())
    mat.CreateStaticFrictionAttr(1.0)
    mat.CreateDynamicFrictionAttr(0.86)
    mat.CreateRestitutionAttr(0.0)
    plate(view, sim, "serve", 0, 505, 90, 10, IVORY)
    for (name, r, h, density, x, y), glaze in zip(LAYERS, (JADE, IVORY, BLUE, JADE, IVORY, BLUE)):
        plate(view, sim, name + "_dish", x, y, 67, 8, glaze)
        v, p = object_pair(view, sim, name, "/" + name, (x, y, TABLE + 8 + h / 2 + 0.25), 0)
        surface, hulls = food(v, name, r / 1000, h / 1000)
        ingredient(p, surface, hulls, density)
    view.GetRootLayer().Export(str(MODELS / "make_burger.usdc"))
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    table = Sdf.CreatePrimInLayer(out, "/Table")
    table.specifier = Sdf.SpecifierDef
    table.referenceList.prependedItems = [Sdf.Reference("./stack_blocks_physics.usdc", "/Table")]
    out.Export(str(MODELS / "make_burger_physics.usdc"))


if __name__ == "__main__":
    main()
