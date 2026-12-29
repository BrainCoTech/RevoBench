"""Paired convex parts for the desk pens and drawer. Builder coordinates are in mm."""

import numpy as np
import trimesh
from build_common import MODELS, layer, physx, xform
from build_open_stapler import finish, shape
from build_proposal_27_reindex_tubes import hull
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial.transform import Rotation

TEXTURES = MODELS.parent / "textures"


def layers():
    view, sim = layer(), layer()
    view.SetDefaultPrim(UsdGeom.Xform.Define(view, "/World").GetPrim())
    UsdGeom.Xform.Define(view, "/World/Objects")
    return view, sim


def save(view, sim, name):
    view.GetRootLayer().Export(str(MODELS / f"{name}.usdc"))
    table = sim.DefinePrim("/Table")
    table.GetReferences().AddReference(str(MODELS / "stack_blocks_physics.usdc"), "/Table")
    physx(table, "ContactReport", "threshold", 0.0)
    for prim in sim.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            physx(prim, "Collision", "contactOffset", 0.00025)
            physx(prim, "Collision", "restOffset", 0.0)
    out = Sdf.Layer.CreateAnonymous()
    out.TransferContent(sim.GetRootLayer())
    out.GetPrimAtPath("/Table").referenceList.explicitItems = [
        Sdf.Reference("./stack_blocks_physics.usdc", "/Table")
    ]
    out.Export(str(MODELS / f"{name}_physics.usdc"))


def materials(view, sim, specs):
    result = {}
    for key, (rgb, metal, rough, static, dynamic, *art) in specs.items():
        mat, contact = finish(view, sim, key, (rgb, metal, rough, static, dynamic))
        if art:
            root = str(mat.GetPath())
            uv = UsdShade.Shader.Define(view, root + "/UV")
            uv.CreateIdAttr("UsdPrimvarReader_float2")
            uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex = UsdShade.Shader.Define(view, root + "/Print")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath("../textures/" + art[0])
            )
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("clamp")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv.ConnectableAPI(), "result"
            )
            shader = UsdShade.Shader.Get(view, root + "/Surface")
            shader.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
        result[key] = mat, contact, rgb
    return result


def circle(radius, z, count=48):
    a = (np.arange(count) + 0.5) * (2 * np.pi / count)
    r = radius / np.cos(np.pi / count)
    return np.column_stack((r * np.cos(a), r * np.sin(a), np.full(count, z)))


def turned(*profile):
    return np.vstack([circle(r, z) for z, r in profile])


def wall(*profile):
    """Split a turned shell into convex sectors with a genuinely open bore."""
    loops = np.array([circle(r, z) for z, outer, inner in profile for r in (outer, inner)])
    for i in range(48):
        yield loops[:, [i - 1, i]].reshape(-1, 3)


def wrap(z0, z1):
    def uv(points, normals):
        x, y, z = points.transpose(2, 0, 1)
        u = np.arctan2(y, x) / (2 * np.pi)
        # Keep each triangle on a continuous turn across the print seam.
        u += np.rint(u[:, :1] - u)
        return np.stack((u + 0.5, (z - z0) / (z1 - z0)), axis=-1)

    return uv


def finish_normals(solid, radial):
    normals = solid.vertex_normals[solid.faces].copy()
    face = solid.face_normals
    if radial:
        # A sector's closing faces should not bias the cylindrical surface normals.
        xy = solid.triangles[:, :, :2]
        unit = xy / np.maximum(np.linalg.norm(xy, axis=2, keepdims=True), 1e-10)
        sign = np.sign((unit.mean(axis=1) * face[:, :2]).sum(axis=1))
        normals[:, :, :2] = unit * (sign * np.linalg.norm(face[:, :2], axis=1))[:, None, None]
        normals[:, :, 2] = face[:, 2, None]
    else:
        flat = np.max(abs(face), axis=1) > 0.999999
        normals[flat] = face[flat, None]
    return normals


class Assembly:
    """A compound rigid body. Both layers and the inertia use the same hulls."""

    def __init__(self, stages, palette, name, pos, yaw=0, fixed=False):
        view, sim = stages
        self.palette = palette
        self.display = xform(view, ("/World/" if fixed else "/World/Objects/") + name, pos)
        self.body = xform(sim, "/" + name, pos)
        self.solids = []
        for prim in (self.display, self.body):
            turn = Gf.Rotation(Gf.Vec3d(0, 0, 1), yaw)
            UsdGeom.Xformable(prim).AddOrientOp().Set(Gf.Quatf(turn.GetQuat()))
        UsdPhysics.RigidBodyAPI.Apply(self.body).CreateKinematicEnabledAttr(fixed)
        physx(self.body, "RigidBody", "sleepThreshold", 0.0)
        physx(self.body, "ContactReport", "threshold", 0.0)

    def part(self, name, key, points, *, radial=False, uv=None, parent=None):
        display, body = parent or (self.display, self.body)
        mat, contact, rgb = self.palette[key]
        vertices = np.unique(np.round(points, 7), axis=0)
        solid = trimesh.Trimesh(vertices * 0.001, hull(vertices), process=False)
        solid.remove_unreferenced_vertices()
        visual = shape(display, name, solid)
        visual.CreateDisplayColorAttr([rgb])
        normals = finish_normals(solid, radial)
        if key == "paper":
            normals[:] = solid.face_normals[:, None, :]
        visual.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.reshape(-1, 3).astype("f")))
        visual.SetNormalsInterpolation("faceVarying")
        if uv:
            coords = uv(solid.triangles * 1000, solid.face_normals)
            st = UsdGeom.PrimvarsAPI(visual).CreatePrimvar(
                "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
            )
            st.Set(Vt.Vec2fArray.FromNumpy(coords.reshape(-1, 2).astype("f")))
        UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(mat)
        prim = shape(body, name, solid).GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        physx(prim, "ConvexHullCollision", "minThickness", 0.0)
        prim.CreateAttribute(
            "physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int, custom=False
        ).Set(255)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(contact, materialPurpose="physics")
        if parent:
            transform, _ = UsdGeom.XformCache().ComputeRelativeTransform(body, self.body)
            solid.apply_transform(np.array(transform).T)
        self.solids.append(solid)

    def weigh(self, mass):
        # Integrate all non-overlapping pieces, then normalize to the assembled mass in kg.
        props = trimesh.util.concatenate(self.solids).mass_properties
        values, axes = np.linalg.eigh(props.inertia * (mass / props.mass))
        if np.linalg.det(axes) < 0:
            axes[:, 2] *= -1
        x, y, z, w = Rotation.from_matrix(axes).as_quat()
        api = UsdPhysics.MassAPI.Apply(self.body)
        api.CreateMassAttr(mass)
        api.CreateCenterOfMassAttr(Gf.Vec3f(*props.center_mass))
        api.CreateDiagonalInertiaAttr(Gf.Vec3f(*values))
        api.CreatePrincipalAxesAttr(Gf.Quatf(w, x, y, z))
