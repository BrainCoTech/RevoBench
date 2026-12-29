"""Shared USD geometry and PhysX helpers for model builders. Dimensions are in mm."""

from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

MODELS = Path(__file__).resolve().parents[1] / "src/revobench/models"


def mm(values):
    return Gf.Vec3d(*values) * 0.001


def physx(prim, api, prop, value):
    prim.AddAppliedSchema(f"Physx{api}API")
    key = "physx" + api + ":" + prop
    prim.CreateAttribute(key, Sdf.ValueTypeNames.Float, custom=False).Set(value)


def layer():
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, "Z")
    return stage


def xform(stage, path, xyz):
    root = UsdGeom.Xform.Define(stage, path)
    root.AddTranslateOp().Set(mm(xyz))
    return root.GetPrim()


def rigid(prim, mass):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
    physx(prim, "RigidBody", "sleepThreshold", 0.0)


def collision(prim):
    UsdPhysics.CollisionAPI.Apply(prim)
    physx(prim, "Collision", "contactOffset", 0.00025)
    physx(prim, "Collision", "restOffset", 0.0)
    material = UsdShade.Material.Get(prim.GetStage(), "/Guide")
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")


def box(root, name, center, size, color):
    part = UsdGeom.Cube.Define(root.GetStage(), root.GetPath().AppendChild(name))
    part.CreateSizeAttr(1.0)
    part.AddTranslateOp().Set(mm(center))
    part.AddScaleOp().Set(Gf.Vec3f(mm(size)))
    if color:
        part.CreateDisplayColorAttr([color])
    else:
        collision(part.GetPrim())
    return part
