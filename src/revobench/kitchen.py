"""Move each ingredient with a right-hand pinch and release it over the bowl."""

import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose

# Two approach angles keep the unused fingers clear of the pan. The nominal
# pinch center is (0, 0.53, 0.86). Translate it to the measured ingredient.
SIDE_ARM = (1.014125, -1.292028, -0.870985, -1.314216, 1.377737, -0.600273, -0.263815)
SIDE_CURL = (0, 1.12, 1.32, 0.9, 0, 1.480769, 1.449079, 1, 0, 1.5, 1.45, 1)
FRONT_ARM = (1.104242, -1.329884, -0.710659, -1.490273, 1.087219, 0.451585, -0.44545)
FRONT_CURL = (
    0,
    1.12,
    1.32,
    0.9,
    0.001573,
    1.56713,
    1.466649,
    1,
    0.000054,
    1.500002,
    1.449761,
    1,
)

# Arm, open thumb and index, remaining fingers, closed thumb and index, pinch height.
GRIPS = (
    (
        SIDE_ARM,
        (1.483629, 1.4267, 0.344169, 0.670389, -0.056415, -0.161241, 0.690658, 0.037555, 0.943713),
        SIDE_CURL,
        (1.484578, 1.4267, 0.847311, 0.071022, 0.022888, -0.1735, 0.681819, 0.616625, 0.475589),
        0.006,
    ),
    (
        SIDE_ARM,
        (1.483541, 1.4267, 0.303375, 0.700688, -0.045621, -0.160357, 0.670182, 0.032642, 0.944145),
        SIDE_CURL,
        (1.484437, 1.4267, 0.794143, 0.124576, 0.028065, -0.1735, 0.67228, 0.572756, 0.527023),
        0.008,
    ),
    (
        FRONT_ARM,
        (1.466531, 1.4267, 0.187045, 0.847054, -0.116353, -0.1735, 0.876418, 0.006357, 0.93019),
        FRONT_CURL,
        (1.47656, 1.4267, 0.670291, 0.352571, -0.111388, -0.1735, 0.944976, 0.478976, 0.452701),
        0.008,
    ),
)


def ingredient_hull(model):
    # The visual mesh has the same geometry as the collision decomposition source.
    mesh = next(p for p in Usd.PrimRange(model) if p.IsA(UsdGeom.Mesh))
    local = np.asarray(UsdGeom.XformCache().ComputeRelativeTransform(mesh, model)[0])
    points = np.asarray(mesh.GetAttribute("points").Get())
    points = (points @ local[:3, :3] + local[3, :3]) * model.GetAttribute("xformOp:scale").Get()
    return points[ConvexHull(points).vertices]


class Kitchen:
    actions = ("Move Potato", "Move Meat 1", "Move Meat 2")
    targets = ("potato_chunk_0", "meat_chunk_1", "meat_chunk_0")
    target = targets[0]

    def __init__(self, sim):
        names = (*self.targets, "cooking_pot", "empty_bowl")
        self.objects = [sim.view.create_rigid_body_view("/" + n) for n in names]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects/" + n) for n in names]
        self.hulls = [ingredient_hull(model) for model in self.models[:3]]
        self.bowl = self.objects[-1]
        fingers = ("thumb", "index", "middle", "ring", "little")
        tips = [f"{BODY}/right_{f}_DIP_Link" for f in fingers]
        self.contacts = sim.view.create_rigid_contact_view(tips, [["/" + n for n in self.targets]] * 5)
        materials = sim.hand.get_material_properties()
        materials[..., :2] = (1.0, 0.9)
        sim.hand.set_material_properties(materials, np.array([0], np.int32))

    def show(self):
        for model, body in zip(self.models, self.objects):
            show_pose(model, body.get_transforms()[0])

    def forces(self):
        return np.linalg.norm(self.contacts.get_contact_force_matrix(STEP), axis=-1)

    def center(self, i):
        state = self.objects[i].get_transforms()[0]
        v = Rotation.from_quat(state[3:]).apply(self.hulls[i]) + state[:3]
        lo, hi = v.min(0), v.max(0)
        return (lo + hi) / 2, lo[2], hi[2]

    def placed(self, i):
        center, bottom, top = self.center(i)
        return (
            np.linalg.norm(center[:2] - self.bowl.get_transforms()[0, :2]) < 0.060
            and 0.825 < bottom < top < 0.927
            and np.linalg.norm(self.objects[i].get_velocities()[0, :3]) < 0.025
            and self.forces()[:, i].max() < 0.15
        )

    def run(self, sim, index):
        if not all(self.placed(i) for i in range(index)):
            raise RuntimeError("Previous ingredient moved")
        yield from sim.move(sim.home, 42, "Settling")
        center, _, _ = self.center(index)
        body = self.objects[index]
        start_z = body.get_transforms()[0, 2]
        arm, opened, curled, closed, dz = GRIPS[index]
        ready = sim.home.copy()
        ready[1] = (*arm, *opened, *curled)
        contact = center + [0, 0, dz]

        def pose(goal, pinch=False):
            q = sim.shift(ready, np.array([np.zeros(3), goal - [0.0, 0.53, 0.86]]))
            if pinch:
                q[1, 7:16] = closed
            return q

        yield from sim.move(pose(contact + [0, 0, 0.145]), 118, "Approaching")
        yield from sim.move(pose(contact + [0, 0, 0.032]), 68, "Lowering hand")
        yield from sim.move(pose(contact), 46, "Aligning")
        yield from sim.move(pose(contact, True), 60, "Grasping")
        raised = contact + [0, 0, 0.154]
        yield from sim.move(pose(raised, True), 94, "Lifting")
        for _ in range(30):
            yield sim.step(sim.target, "Checking pinch")
            force = self.forces()[:, index]
            if (
                body.get_transforms()[0, 2] - start_z <= 0.1
                or force[:2].min() <= 0.08
                or force[2:].max() >= 0.15
            ):
                raise RuntimeError("Ingredient slipped")

        offset = ((0.022, 0.022), (0.016, -0.026), (-0.025, 0.012))[index]
        goal = self.bowl.get_transforms()[0, :2] + offset
        above = raised.copy()
        above[:2] += goal - self.center(index)[0][:2]
        yield from sim.move(pose(above, True), 152, "Moving to bowl")
        if self.forces()[:2, index].min() < 0.08:
            raise RuntimeError("Ingredient slipped")
        drop = above + np.r_[goal, 0.943] - self.center(index)[0]
        yield from sim.move(pose(drop, True), 62, "Lowering")
        yield from sim.move(pose(drop), 46, "Releasing")
        yield from sim.move(pose(drop + [0, 0, 0.072]), 54, "Withdrawing")
        yield from sim.move(sim.home, 108, "Returning home")
        for _ in range(60):
            yield sim.step(sim.home, "Checking bowl")
            if not all(self.placed(i) for i in range(index + 1)):
                raise RuntimeError("Outside bowl")
