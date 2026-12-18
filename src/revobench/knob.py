"""Turn the spring-loaded dial through left fingertip contact."""

import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP


class Knob:
    actions = ("Turn Knob",)
    target = "knob"
    # Calibrated against the five pad surfaces and the elliptical rim, in radians.
    arm = (1.24874, -1.47172, -1.40003, -1.18215, -0.19131, -0.10922, -0.45955)
    # fmt: off
    spread = np.array([
        1.76083, 1.41542, -0.02637, 0.66045, 0.34146,
        0.11836, 0.34766, 0.70568, 0.78606,
        0.05059, 0.05, 0.71915, 0.80523,
        -0.04021, 0.05, 0.66035, 0.74914,
        -0.1128, 0.26595, 0.75487, 0.70944,
    ])
    # fmt: on
    # fmt: off
    pinch = np.array([
        1.75522, 1.4043, 0.23296, 0.7032, 0.22014,
        -0.1625, 0.50745, 0.71348, 0.71373,
        -0.10348, 0.20099, 0.89845, 0.81944,
        0.1021, 0.19577, 0.83447, 0.79884,
        0.1625, 0.4396, 0.66973, 0.66171,
    ])
    # fmt: on

    def __init__(self, sim):
        self.unit = sim.view.create_articulation_view("/knob/root_joint")
        index = self.unit.shared_metatype.link_names.index("link_0")
        self.pivot = self.unit.get_link_transforms()[0, index, :3].copy()
        sensors = [
            f"{BODY}/left_{finger}_{joint}_Link"
            for finger in ("thumb", "index", "middle", "ring", "little")
            for joint in ("MCP", "PIP", "DIP")
        ]
        self.pads = sim.view.create_rigid_contact_view("/knob/link_0", sensors)
        obj = sim.stage.GetPrimAtPath("/World/Objects/knob")
        self.scale = np.array(obj.GetAttribute("xformOp:scale").Get())[:, None]
        link = UsdGeom.Xformable(obj.GetChild("Model").GetChild("link_0"))
        self.rest = np.array(link.GetLocalTransformation()).T
        with Usd.EditContext(sim.stage, sim.edits):
            self.transform = link.MakeMatrixXform()
            self.transform.Set(Gf.Matrix4d(self.rest.T.tolist()))

    def angle(self):
        return float(self.unit.get_dof_positions()[0, 0])

    def loads(self):
        forces = self.pads.get_contact_force_matrix(STEP)
        return np.linalg.norm(forces, axis=-1).reshape(5, 3).sum(axis=1)

    def squeeze(self, q, loads, goal, rate):
        change = np.clip((goal - loads) * rate, -0.01, 0.015)
        self.grip = np.clip(self.grip + change, 0, 1)
        fraction = np.repeat(self.grip, [5, 4, 4, 4, 4])
        q[0, 7:] = self.spread + (self.pinch - self.spread) * fraction

    def run(self, sim, index):
        approach = sim.home.copy()
        approach[0] = np.r_[self.arm, self.spread]
        retreat = np.array([[-0.1, 0, 0], [0, 0, 0]])
        yield from sim.move(sim.shift(approach, retreat), 135, "Approaching")
        yield from sim.move(approach, 90, "Aligning")
        # Each finger closes independently. The dial has no commanded motion.
        self.grip = np.zeros(5)
        stable = 0
        for _ in range(240):
            loads = self.loads()
            stable = stable + 1 if np.all(loads > 0.05) else 0
            if stable >= 30:
                break
            q = sim.target.copy()
            self.squeeze(q, loads, 1.3, 0.009)
            yield sim.step(q, "Grasping")
        else:
            raise RuntimeError("Grip missed")
        stable = 0
        contacts = np.zeros(5)
        for tick in range(220):
            error = np.radians(35) - self.angle()
            stable = stable + 1 if abs(error) < np.radians(2) else 0
            if stable >= 16:
                if np.min(contacts) < tick * 0.8:
                    raise RuntimeError("Grip slipped")
                break
            # The positive joint axis points along negative world X.
            step = np.clip(error * 0.12, -0.003, 0.006)
            radius = sim.palms(sim.target)[0, :3, 3] - self.pivot
            delta = Rotation.from_euler("x", -step).apply(radius) - radius
            q = sim.shift(sim.target, [delta, np.zeros(3)], [[-step, 0, 0], [0, 0, 0]])
            loads = self.loads()
            contacts += loads > 0.05
            self.squeeze(q, loads, 1.8, 0.004)
            yield sim.step(q, "Holding" if stable else "Turning")
        else:
            raise RuntimeError("Turn missed")
        q = sim.target.copy()
        q[0, 7:] = self.spread
        yield from sim.move(q, 45, "Releasing")
        yield from sim.move(sim.shift(q, retreat), 75, "Withdrawing")
        yield from sim.move(sim.home, 145, "Returning home")
        for _ in range(60):
            yield sim.step(sim.home, "Checking return")
            if abs(self.angle()) > np.radians(5) or self.loads().sum() > 0.05:
                raise RuntimeError("Spring return failed")

    def show(self):
        # Undo the parent scale after rotating the physical ellipse in world space.
        pose = self.rest.copy()
        rot = Rotation.from_euler("x", -self.angle()).as_matrix()
        pose[:3, :3] = rot @ (self.scale * self.rest[:3, :3]) / self.scale
        self.transform.Set(Gf.Matrix4d(pose.T.tolist()))
