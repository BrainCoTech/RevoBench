"""Two index fingers scratch a free spindle and strike four return springs."""

from collections import defaultdict
from functools import lru_cache

import numpy as np

from .tabletop.safety import reporting_links, require, verify_motion

HZ = 480
SUBSTEPS = 8
HALF = 24 * SUBSTEPS
INTRO = (108 + 60) * SUBSTEPS
SEQUENCE = (0, 1, 2, 3, 2, 0, 3, 1)
PADS = tuple(f"pad_{i}" for i in range(4))
SPINDLE = np.array([-0.215, 0.440])
TRIGGER = -0.002
DRAG = 0.011  # N m s / rad


@lru_cache(maxsize=256)
def shape(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return "desk" if name == "Table" else name, "_DIP_rubber_link/" in path


def verify_set(history, inertia):
    """Score ordered pad edges and two distinct, finger-driven half-strokes per beat.

    Columns are spindle angle, four signed key positions, five index loads,
    spindle speed, left finger azimuth and its friction impulse about the spindle.
    """
    samples = np.asarray(history, float)
    total = INTRO + len(SEQUENCE) * 2 * HALF + (64 + 108) * SUBSTEPS
    require(samples.shape == (total, 13) and np.isfinite(samples).all(), "Incomplete DJ evidence")
    angle, travel = samples[:, 0], samples[:, 1:5]
    normal, force = samples[:, 5], samples[:, 6:10]
    speed, finger, impulse = samples[:, 10:].T
    require(np.all(samples[:, 5:10] >= 0) and inertia > 0, "Invalid finger loads or inertia")
    require(np.all((travel >= -0.0046) & (travel < 0.0001)), "Pad travel exceeded stop")
    down = travel < TRIGGER
    edges = np.diff(down.astype(int), axis=0, prepend=0)
    presses = np.argwhere(edges > 0)
    releases = np.argwhere(edges < 0)
    require(
        tuple(presses[:, 1]) == tuple(releases[:, 1]) == SEQUENCE and not down[-1].any(),
        "Missing, held or out-of-order pad",
    )
    # Check the passive spindle's angular momentum budget against *only*
    # the left index friction anchors. A target motor or a shove from another
    # body cannot supply the measured momentum under a stationary finger.
    rotation = np.diff(angle, prepend=0)
    sweep = np.diff(np.unwrap(finger), prepend=finger[0])
    expected = inertia * np.diff(speed, prepend=0) + DRAG * speed / HZ
    residual = abs(expected - impulse)
    require(
        np.max(abs(rotation * HZ - speed)) < 0.4
        and np.max(residual) < 0.00005
        and np.sum(residual) < 0.03 * np.sum(abs(impulse)),
        "Unexplained spindle motion or external drive",
    )
    report = []
    for beat, pad in enumerate(SEQUENCE):
        start = INTRO + beat * 2 * HALF
        end = start + 2 * HALF
        pressed, released = int(presses[beat, 0]), int(releases[beat, 0])
        require(
            end - HALF // 3 <= pressed < end <= released < end + HALF
            and np.all(travel[start + HALF : start + HALF + 24] > -0.001)
            and force[pressed, pad] > 0.05
            and np.all(travel[released + 48 : released + 72, pad] > -0.001),
            "Off-beat pad or missing return",
        )
        strokes = []
        for direction, offset in ((1, start), (-1, start + HALF)):
            window = slice(offset, offset + HALF)
            # Do not count unloaded coasting, backtracking, or the opposite half.
            driven = (
                (normal[window] > 0.1)
                & (direction * speed[window] > 0.5)
                & (direction * rotation[window] * HZ > 0.5)
                & (direction * sweep[window] * HZ > 0.5)
            )
            arc = float(direction * rotation[window][driven].sum())
            work = float((impulse[window][driven] * speed[window][driven]).sum())
            require(
                driven.sum() >= 64
                and arc > 0.25
                and work > 0.002
                and residual[window].sum() < 0.03 * abs(impulse[window]).sum(),
                "Missing finger-driven scratch",
            )
            strokes.append({"steps": int(driven.sum()), "radians": arc, "work_J": work})
        # The falling key must be pressed by the right index while the left
        # is still on its return stroke. A press elsewhere in the beat is invalid.
        struck = down[window, pad] & (force[window, pad] > 0.05)
        overlap = int((struck & driven).sum())
        require(overlap >= 8, "Pad and reverse scratch did not coincide")
        report.append(
            {
                "pad": pad,
                "press": pressed,
                "release": released,
                "overlap_steps": overlap,
                "forward": strokes[0],
                "reverse": strokes[1],
            }
        )
    return {"beats": report, "relative_impulse_error": float(residual.sum() / abs(impulse).sum())}


class Turntable:
    robot = "tabletop_revotron"
    actions = ("DJ Set",)
    target = ("vinyl", "pad_0")

    def __init__(self, sim):
        from pxr import Usd, UsdGeom

        from .physics import STEP

        require(STEP == 1 / HZ, "Expected 480 Hz physics")
        self.sim = sim
        self.robot_links = reporting_links(sim)
        require(len(self.robot_links) == 66, "Incomplete robot reporting")
        self.elbows = [sim.meta.link_names.index(f"Link4_{s}") for s in "LR"]
        self.tip = sim.meta.link_names.index("left_index_DIP_Link")
        self.unit = sim.view.create_articulation_view("/DJConsole")
        parts = ("vinyl", *PADS)
        self.joints = [self.unit.shared_metatype.dof_names.index(p + "_joint") for p in parts]
        spindle = sim.view.create_rigid_body_view("/DJConsole/vinyl")
        self.inertia = float(spindle.get_inertias()[0, 8])
        require(
            self.unit.shared_metatype.fixed_base
            and self.unit.get_dof_stiffnesses()[0, self.joints[0]] == 0
            and np.allclose(self.unit.get_dof_stiffnesses()[0, self.joints[1:]], 140)
            and np.allclose(
                self.unit.get_dof_dampings()[0, self.joints], [DRAG, 0.8, 0.8, 0.8, 0.8]
            ),
            "Unexpected bearing drag or switch springs",
        )
        sim.set_hand_friction(0.95, 0.85)
        self.history = []
        self.pair_depth = defaultdict(float)
        self.max_elbow = 0
        self.result = None
        self.command = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        model = sim.stage.GetPrimAtPath("/World/Objects/console/Model")
        with Usd.EditContext(sim.stage, sim.edits):
            self.links = [
                UsdGeom.Xformable(model.GetChild(name)).MakeMatrixXform()
                for name in self.unit.shared_metatype.link_names
            ]
            self.lamps = [
                model.GetChild("Looks")
                .GetChild(f"light_{i}")
                .GetChild("Surface")
                .GetAttribute("inputs:emissiveColor")
                for i in range(4)
            ]
            self.faces = [
                model.GetChild("Looks")
                .GetChild(name)
                .GetChild("Surface")
                .GetAttribute("inputs:emissiveColor")
                for name in PADS
            ]
            self.colors = [lamp.Get() for lamp in self.lamps]
        self.lit = [False] * 4

    def show(self):
        from pxr import Gf

        from .physics import matrices

        poses = matrices(self.unit.get_link_transforms()[0])
        poses[:, :3, 3] -= poses[0, :3, 3].copy()
        for link, pose in zip(self.links, poses, strict=True):
            link.Set(Gf.Matrix4d(pose.T.tolist()))
        # Illuminate the diffuser only on actual switch travel. No animation clock.
        depth = self.unit.get_dof_positions()[0, self.joints[1:]]
        for i, active in enumerate(depth < TRIGGER):
            if self.lit[i] != active:
                self.lamps[i].Set(self.colors[i] * (6 if active else 1))
                self.faces[i].Set(self.colors[i] * (3 if active else 0))
                self.lit[i] = active

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.sim.target - self.previous) * (self.part / SUBSTEPS)
        self.command[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(self.command, self.instances)

    def sample(self):
        """Gather both contact windows and the signed friction impulse about Z."""
        links = self.sim.hand.get_link_transforms()[0]
        self.max_elbow = max(self.max_elbow, float(links[self.elbows, 2].max()))
        load = np.zeros(5)
        impulse_z = 0
        # Read once per fetch. A second contact read can discard the friction anchors.
        heads, data, anchors = self.sim.sim.get_full_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, soft_a = shape(h.actor0, h.collider0)
            b, soft_b = shape(h.actor1, h.collider1)
            kind = "soft" if soft_a or soft_b else "rigid"
            hand, obj = (a, b) if a in self.robot_links else (b, a)
            vinyl = hand == "left_index_DIP_Link" and obj == "vinyl"
            if vinyl:
                start = h.friction_anchors_offset
                for j in range(start, start + h.num_friction_anchors_data):
                    anchor = anchors[j]
                    x, y = np.array(anchor.position)[:2] - SPINDLE
                    impulse_z += (1 if a == "vinyl" else -1) * (
                        x * anchor.impulse[1] - y * anchor.impulse[0]
                    )
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                require(np.isfinite(force) and np.isfinite(depth), "Invalid contact")
                if force < 1e-6 and depth <= 0:
                    continue
                key = (a, b, kind)
                self.pair_depth[key] = max(self.pair_depth[key], depth)
                if vinyl:
                    load[0] += force
                elif hand == "right_index_DIP_Link" and obj in PADS:
                    load[PADS.index(obj) + 1] += force
        q = self.unit.get_dof_positions()[0, self.joints]
        speed = self.unit.get_dof_velocities()[0, self.joints[0]]
        tip = links[self.tip, :2] - SPINDLE
        require(
            not self.unit.get_dof_velocity_targets().any()
            and not self.unit.get_dof_position_targets().any()
            and not self.unit.get_dof_actuation_forces().any(),
            "Externally driven DJ console",
        )
        self.history.append((*q, *load, speed, np.arctan2(tip[1], tip[0]), impulse_z))
        require(len(self.history) == self.sim.clock, "Skipped DJ physics sample")

    def move(self, goal, ticks, label):
        for q in self.sim.interpolate(goal, ticks):
            self.part = 0
            self.previous = self.sim.target
            self.sim.step(q, label)
            self.sample()
            yield label

    def run(self, sim, index):
        require(sim is self.sim and index == 0 and not self.history, "Reset the scene first")

        def pose(angle, pad, left, right):
            # Extend PIP/DIP so the pulp leads the nail. Compensate the contact
            # point relative to the upright fingertip used by sim.point.
            record = [-0.215 + 0.07 * np.cos(angle), 0.44 + 0.07 * np.sin(angle), 0.892 + left]
            button = [0.148 + 0.058 * (pad % 2), 0.46 - 0.056 * (pad // 2), 0.8765 + right]
            offset = np.array([[0.005, 0.010, 0.004], [-0.0105, 0.0182, 0.0126]])
            goal = sim.point([record, button] - offset)
            goal[:, 14:16] = ((0.42, 0.18), (0.2, 0.09))
            return goal

        ready = pose(0, 0, 0.085, 0.085)
        yield from self.move(ready, 108, "Approaching")
        yield from self.move(pose(-0.42, 0, 0.0045, 0.022), 34, "Cueing")
        yield from self.move(pose(-0.42, 0, -0.010, 0.022), 26, "Cueing")
        for beat, pad in enumerate(SEQUENCE):
            for direction in (1, -1):
                # Keep MT on the previous spring through release, then follow
                # the next key before the descending half of the stroke.
                if direction < 0:
                    self.target = ("vinyl", PADS[pad])
                # Compensate arm deflection on the longer reach across the record.
                left = -0.0145 if direction > 0 else -0.010
                goal = pose(0.42 * direction, pad, left, 0.022 if direction > 0 else -0.0056)
                yield from self.move(goal, 24, f"Beat {beat + 1} / 8   ·   Pad {pad + 1}")
        yield from self.move(ready, 64, "Releasing")
        yield from self.move(sim.home, 108, "Returning home")
        self.result = {
            "safety": verify_motion(self.max_elbow, self.pair_depth, self.robot_links),
            **verify_set(self.history, self.inertia),
        }
