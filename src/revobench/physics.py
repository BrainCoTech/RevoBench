"""Private PhysX stage for the active skill. The viewport receives measured poses only."""

from pathlib import Path

import carb
import numpy as np
import omni.physx
from omni.physics import tensors
from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD
from pxr import Gf, Sdf, Usd, UsdGeom, UsdUtils
from scipy.spatial.transform import Rotation

from .contact import ROBOT
from .motion import forward, reach

STEP = 1 / 480
BODY = "/revotron_bimanual"

# Both index fingers pointing down. The remaining fingers clear the work surface.
_FINGERS = [0.16, 0.2, 0.1, 0.09, 0.1, 0, 0.61, 0.62, 0.34] + [0, 0.19, 0.62, 0.41] * 3
INDEX_POSE = np.array(
    [
        [1.339688, -0.750209, -0.324167, -1.883029, 0.756122, 0.665614, 0.490495, *_FINGERS],
        [1.371924, -0.638804, -0.364974, -1.900423, 0.696235, 0.588069, 0.554401, *_FINGERS],
    ]
)
INDEX_PADS = np.array([[-0.058, 0.419, 0.8585], [0.098, 0.419, 0.8585]])


def matrices(poses):
    world = np.tile(np.eye(4), (len(poses), 1, 1))
    world[:, :3, :3] = Rotation.from_quat(poses[:, 3:]).as_matrix()
    world[:, :3, 3] = poses[:, :3]
    return world


def show_pose(obj, pose):
    x, y, z, i, j, k, w = pose.tolist()
    obj.GetAttribute("xformOp:translate").Set(Gf.Vec3d(x, y, z))
    obj.GetAttribute("xformOp:orient").Set(Gf.Quatf(w, i, j, k))


class Physics:
    def __init__(self, stage, edits, *models):
        self.stage, self.edits = stage, edits
        self.sim = omni.physx.get_physx_simulation_interface()
        if self.sim.get_attached_stage():
            raise RuntimeError("Stop the Kit timeline before starting a skill")
        folder = Path(__file__).with_name("models")
        physics = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(physics, "Z")
        UsdGeom.SetStageMetersPerUnit(physics, 1.0)
        physics.GetRootLayer().subLayerPaths = [
            str(folder / f"{name}_physics.usdc") for name in models
        ]
        self.sid = UsdUtils.StageCache.Get().Insert(physics)
        try:
            self.sim.attach_stage(self.sid.ToLongInt())
            self.sim.simulate(STEP, 0)
            self.sim.fetch_results()
            self.view = tensors.create_simulation_view("numpy", self.sid.ToLongInt())
            self.hand = self.view.create_articulation_view(BODY + "/root_joint")
            self.meta = self.hand.shared_metatype
            robot = stage.GetPrimAtPath(ROBOT)
            self.inverse = np.asarray(
                UsdGeom.XformCache().GetLocalToWorldTransform(robot).GetInverse()
            ).T
            self.links = {
                i: robot.GetChild(n).GetAttribute("xformOp:transform")
                for i, n in enumerate(self.meta.link_names)
                if robot.GetChild(n)
            }
            self.bind()
        except Exception:
            self.close()
            raise

    def close(self):
        if self.sim.get_attached_stage() == self.sid.ToLongInt():
            self.sim.detach_stage()
        UsdUtils.StageCache.Get().Erase(self.sid)

    def show(self):
        local = self.inverse @ matrices(self.hand.get_link_transforms()[0])
        with Usd.EditContext(self.stage, self.edits), Sdf.ChangeBlock():
            for i, attr in self.links.items():
                attr.Set(Gf.Matrix4d(local[i].T.tolist()))
            self.show_objects()


def joint_names(side):
    yield from (f"Joint{i}_{side[0].upper()}" for i in range(1, 8))
    for finger in ("thumb", "index", "middle", "ring", "little"):
        base = ("CMP", "CMR") if finger == "thumb" else ("MPR",)
        for joint in (*base, "MCP", "PIP", "DIP"):
            yield f"{side}_{finger}_{joint}_joint"


class Manipulation(Physics):
    """Two arms with 7 + 21 named joints per side. Goals are absolute radians."""

    def __init__(self, stage, edits, scene, controller):
        self.controller = controller
        super().__init__(stage, edits, getattr(controller, "robot", "revotron"), scene)

    def bind(self):
        self.ids = np.array(
            [
                [self.meta.dof_names.index(n) for n in joint_names(side)]
                for side in ("left", "right")
            ]
        )
        self.home = self.hand.get_dof_position_targets()[0, self.ids].astype(float)
        self.target = self.home.copy()
        self.bounds = self.hand.get_dof_limits()[0, self.ids]
        self.clock = 0
        self.arms = []
        poses = matrices(self.hand.get_link_transforms()[0])
        for side, suffix, sign in (("left", "L", 1), ("right", "R", -1)):
            chain = poses[[self.meta.link_names.index(f"Link{i}_{suffix}") for i in range(1, 8)]]
            hand = (
                np.linalg.inv(chain[-1])
                @ poses[self.meta.link_names.index(side + "_hand_base_link")]
            )
            chain[1:] = np.linalg.inv(chain[:-1]) @ chain[1:]
            axes = np.zeros((7, 3))
            axes[:, 2] = (sign, 1, sign, 1, sign, 1, sign)
            self.arms.append((chain, axes, hand))
        self.task = self.controller(self)
        self.before_step = getattr(self.task, "before_step", None)

    def set_hand_friction(self, static, dynamic):
        """Change only friction, retaining the silicone pads' compliance."""
        materials = self.hand.get_material_properties()
        materials[..., :2] = (static, dynamic)
        self.hand.set_material_properties(materials, np.array([0], np.int32))

    def palms(self, q):
        return np.array(
            [
                forward(links, axes, q[i, :7] - self.home[i, :7])[-1] @ hand
                for i, (links, axes, hand) in enumerate(self.arms)
            ]
        )

    def shift(self, q, delta, rotation=None):
        """Translate the palms in world space and optionally rotate about each palm base."""
        goal = self.palms(q)
        goal[:, :3, 3] += delta
        if rotation is not None:
            goal[:, :3, :3] = Rotation.from_rotvec(rotation).as_matrix() @ goal[:, :3, :3]
        result = q.copy()
        for i, (links, axes, hand) in enumerate(self.arms):
            current = links.copy()
            current[:, :3, :3] = (
                links[:, :3, :3]
                @ Rotation.from_rotvec(axes * (q[i, :7] - self.home[i, :7])[:, None]).as_matrix()
            )
            low, high = self.bounds[i, :7].T - q[i, :7]
            change = reach(current, axes, hand, low, high, goal[i])
            if change is None:
                raise RuntimeError("Arm limit")
            result[i, :7] += change
        return result

    def point(self, fingertips):
        return self.shift(INDEX_POSE, fingertips - INDEX_PADS)

    def interpolate(self, goal, ticks):
        initial = self.target
        for t in np.arange(1, ticks + 1) / ticks:
            yield initial + (goal - initial) * t**3 * (10 + t * (6 * t - 15))

    def move(self, goal, ticks, label):
        for q in self.interpolate(goal, ticks):
            yield self.step(q, label)

    def translate(self, delta, ticks, status):
        # A common Cartesian displacement keeps the palms the same distance apart.
        last = 0
        for t in np.arange(1, ticks + 1) / ticks:
            u = t**3 * (10 + t * (6 * t - 15))
            q = self.shift(self.target, np.array(delta) * (u - last))
            last = u
            yield self.step(q, status)

    def step(self, q, label):
        self.target = q
        command = np.empty((1, 56), np.float32)
        command[0, self.ids] = q
        self.hand.set_dof_position_targets(command, np.array([0], np.int32))
        # show() reads tensors directly. Skip writing every substep to the
        # private stage, and restore Kit's process-wide setting before yielding.
        settings = carb.settings.get_settings()
        writeback = settings.get(SETTING_UPDATE_TO_USD)
        if writeback:
            settings.set(SETTING_UPDATE_TO_USD, False)
        try:
            # Fetch each substep so the contact matrix contains the latest impulse only.
            for _ in range(8):
                if self.before_step:
                    self.before_step()
                self.clock += 1
                self.sim.simulate(STEP, self.clock * STEP)
                self.sim.fetch_results()
        finally:
            if writeback:
                settings.set(SETTING_UPDATE_TO_USD, writeback)
        return label

    def show_objects(self):
        self.task.show()
