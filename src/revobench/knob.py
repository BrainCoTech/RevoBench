"""Turn the spring-loaded dial through left fingertip contact."""

import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation


class Knob:
    robot = "tabletop_revotron"
    actions = ("Turn Knob",)
    target = "knob"
    target_deg = 35
    # Pre-rotate the wrist for a thumb-opposed pinch on the 80 mm barrel.
    arm = (1.215640, -1.466205, -1.295296, -1.064886, 0.193501, -0.591300, -0.180174)
    # fmt: off
    spread = np.array([
        1.714249, 1.324140, 0.073412, 0.636693, 0.376338,
        0.156891, 0.319574, 0.810704, 0.384066,
        0.053536, 0.035653, 0.974938, 0.595204,
        -0.089734, 0.186268, 0.571575, 0.868080,
        -0.196747, 0.343531, 0.384618, 1.270588,
    ])
    pinch = np.array([
        1.713946, 1.327095, 0.214396, 0.670675, 0.253218,
        0.046851, 0.474761, 0.760500, 0.222633,
        0.021699, 0.159884, 1.080264, 0.435118,
        -0.040588, 0.268282, 0.698983, 0.823969,
        -0.058076, 0.355692, 0.633810, 0.978114,
    ])
    # fmt: on

    def __init__(self, sim):
        from .physics import BODY, STEP

        self.sim = sim
        self.dt = STEP
        self.previous = sim.home
        self.command = np.empty((1, 56), np.float32)
        self.instances = np.array([0], np.int32)
        self.unit = sim.view.create_articulation_view("/knob/root_joint")
        self.link = self.unit.shared_metatype.link_names.index("link_0")
        self.pivot = self.unit.get_link_transforms()[0, self.link, :3].copy()
        sensors = [
            f"{BODY}/left_{finger}_{joint}_Link"
            for finger in ("thumb", "index", "middle", "ring", "little")
            for joint in ("MCP", "PIP", "DIP")
        ]
        self.pads = sim.view.create_rigid_contact_view("/knob/link_0", sensors)
        link = UsdGeom.Xformable(sim.stage.GetPrimAtPath("/World/Objects/knob/Model/link_0"))
        with Usd.EditContext(sim.stage, sim.edits):
            self.transform = link.MakeMatrixXform()
            self.show()

    def before_step(self):
        # Linearly interpolate the robot targets between 60 Hz control ticks.
        part = self.sim.clock % 8 + 1
        q = self.previous + (self.sim.target - self.previous) * (part / 8)
        self.command[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(self.command, self.instances)
        if part == 8:
            self.previous = self.sim.target

    def angle(self):
        return float(self.unit.get_dof_positions()[0, 0])

    def loads(self):
        forces = self.pads.get_contact_force_matrix(self.dt)
        return np.linalg.norm(forces, axis=-1).reshape(5, 3).sum(axis=1)

    def squeeze(self, q, loads):
        change = np.clip((1.2 - loads) * 0.004, -0.01, 0.01)
        self.grip = np.clip(self.grip + change, 0, 1)
        fraction = np.repeat(self.grip, [5, 4, 4, 4, 4])
        q[0, 7:] = self.spread + (self.pinch - self.spread) * fraction

    def run(self, sim, index):
        approach = sim.home.copy()
        approach[0] = np.r_[self.arm, self.spread]
        retreat = np.array([[-0.1, 0, 0], [0, 0, 0]])
        yield from sim.move(sim.shift(approach, retreat), 135, "Approaching")
        yield from sim.move(approach, 90, "Aligning")
        # Start just outside the rim, then close each pad under force feedback.
        self.grip = np.full(5, 0.65)
        q = approach.copy()
        q[0, 7:] += 0.65 * (self.pinch - self.spread)
        yield from sim.move(q, 45, "Closing")
        stable = 0
        for _ in range(160):
            loads = self.loads()
            stable = stable + 1 if np.all(loads > 0.05) else 0
            if stable >= 40:
                break
            q = sim.target.copy()
            self.squeeze(q, loads)
            yield sim.step(q, "Grasping")
        else:
            raise RuntimeError("Grip missed")

        stable = 0
        contacts = np.zeros(5)
        for tick in range(240):
            error = np.radians(self.target_deg) - self.angle()
            if error < -np.radians(0.5):
                raise RuntimeError("Turn overshot the mark")
            stable = stable + 1 if abs(error) < np.radians(0.2) else 0
            if stable >= 46:
                if np.min(contacts) < tick * 0.8:
                    raise RuntimeError("Grip slipped")
                break
            # Positive angles turn about -X. Move only the hand around the shaft.
            step = np.clip(error * 0.05, -0.003, min(0.006, (tick + 1) * 0.0003))
            radius = sim.palms(sim.target)[0, :3, 3] - self.pivot
            delta = Rotation.from_euler("x", -step).apply(radius) - radius
            q = sim.shift(sim.target, [delta, np.zeros(3)], [[-step, 0, 0], [0, 0, 0]])
            loads = self.loads()
            contacts += loads > 0.05
            self.squeeze(q, loads)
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
            if abs(self.angle()) > np.radians(0.5) or self.loads().sum() > 0.05:
                raise RuntimeError("Spring return failed")

    def show(self):
        # The two inlaid pointers and MT surface follow the same measured rigid pose.
        x, y, z, i, j, k, w = self.unit.get_link_transforms()[0, self.link].tolist()
        pose = Gf.Matrix4d().SetRotate(Gf.Quatd(w, i, j, k))
        self.transform.Set(pose.SetTranslateOnly(Gf.Vec3d(x, y, z)))
