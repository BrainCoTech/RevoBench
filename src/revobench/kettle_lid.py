"""Lift a free pour-over kettle lid, park it upright, then return its key to the notch."""

from functools import lru_cache

import numpy as np
from scipy.spatial.transform import Rotation

from .tabletop.safety import reporting_links, require, verify_motion

HZ = 480
SUBSTEPS = 8
SEAT = 0.147
SKIRT = 0.010
DESK = 0.8225
PARK = np.array([0.245, 0.465, DESK + SKIRT])

# Right arm and finger angles in radians at the neck of the knob.
# The thumb opposes the index and middle pads. Keep the other two fingers
# outside the flange, clear of the kettle handle and the work surface.
ARM = (0.612100, -1.350491, -0.650251, -1.237634, 0.723050, 0.369017, -0.642763)
# fmt: off
TOUCH = (
    1.524072, 1.425700, -0.082499, 0.675430, 0.884036,
    0.145532, 1.081514, 0.558160, 0.527460,
    -0.347100, 1.158473, 0.802959, 0.198726,
    -0.322, 0.58, 0.28, 0.59,
    -0.35, 0.55, 0.31, 0.49,
)
# fmt: on
OPEN = np.array(TOUCH)
OPEN[[3, 6, 10]] = (0.590324, 1.032734, 1.114029)
GRIP = np.array(TOUCH)
GRIP[[2, 6, 10]] = (0.001916, 1.160783, 1.230695)

# The two brass sectors retain a narrow outer bearing land over the notch.
ANGLES = (np.arange(64) + 0.5) * (2 * np.pi / 64)
RADII = np.where(np.cos(ANGLES) > np.cos(np.pi / 32), 47.6, 45.5)
BEARINGS = np.column_stack((RADII * np.cos(ANGLES), RADII * np.sin(ANGLES), np.zeros(64)))


def verify_seat(base, lid):
    """Test the flange, skirt and asymmetric key in the moving kettle's frame."""
    body = Rotation.from_quat(base[3:]).inv()
    centre = body.apply(lid[:3] - base[:3]) * 1000 - [0, 0, 1000 * SEAT]
    axes = (body * Rotation.from_quat(lid[3:])).as_matrix()
    tilt = np.degrees(np.arccos(np.clip(axes[2, 2], -1, 1)))
    yaw = np.degrees(np.arctan2(axes[1, 0], axes[0, 0]))
    require(tilt < 1.0, "Lid tilted")
    # Allow for both the lean of the 10 mm skirt and the flats of the 64-gon.
    bottom = centre - axes[:, 2] * (1000 * SKIRT)
    offset = max(np.linalg.norm(centre[:2]), np.linalg.norm(bottom[:2]))
    require(offset + 40.7 < 43 * np.cos(np.pi / 64), "Skirt outside mouth")

    # A centred 6.2 degree tongue fits an 11.25 degree notch. Also check the
    # translated corners, since an off-centre lid can foul either side wall.
    require(abs(yaw) < 5.625 - 3.1, "Lid key turned away from notch")
    a = np.deg2rad(3.1)
    corners = [
        [r * np.cos(a), side * r * np.sin(a), z]
        for side in (-1, 1)
        for r in (43, 45.9)
        for z in (0, -5)
    ]
    key = np.asarray(corners) @ axes.T + centre
    require(
        np.all(np.abs(key[:, 1]) < key[:, 0] * np.tan(np.pi / 32))
        and np.linalg.norm(key[:, :2], axis=1).max() < 47.4 * np.cos(np.pi / 64),
        "Key misses brass notch",
    )
    local = (BEARINGS - centre) @ axes
    radii = np.linalg.norm(local[:, :2], axis=1)
    gap = np.abs(local[:, 2])
    seated = (radii >= 40.7) & (radii <= 48.4 * np.cos(np.pi / 64)) & (gap < 0.25)
    require(seated.all(), "Flange does not sit flush around the rim")
    return {
        "seated_sectors": int(seated.sum()),
        "max_gap_mm": float(gap.max()),
        "tilt_deg": float(tilt),
        "yaw_error_deg": float(abs(yaw)),
        "skirt_offset_mm": float(offset),
    }


def verify_parked(base, lid):
    """The complete flange must clear the fill opening with the skirt on the desk."""
    distance = np.linalg.norm(lid[:2] - base[:2])
    require(distance > 0.043 + 0.0488, "Mouth still covered")
    require(abs(lid[2] - DESK - SKIRT) < 0.00025, "Skirt off desk")
    up = Rotation.from_quat(lid[3:]).as_matrix()[2, 2]
    require(up > np.cos(np.deg2rad(1)), "Lid not upright")
    return {"distance_mm": float(1000 * distance)}


def verify_rest(poses, parked):
    """Bound movement over the entire observation window, including intermediate steps."""
    poses = np.asarray(poses)
    steps = int(HZ * (0.8 if parked else 1.5))
    require(len(poses) >= steps, "Insufficient release time")
    drift = np.linalg.norm(poses[:, :3] - poses[0, :3], axis=1)
    orientations = Rotation.from_quat(poses[:, 3:])
    turn = (orientations[0].inv() * orientations).magnitude()
    require(drift.max() < 0.00025 and turn.max() < np.deg2rad(0.35), "Lid moved after release")
    return {
        "rest_steps": len(poses),
        "drift_mm": float(drift.max() * 1000),
        "rotation_deg": float(np.rad2deg(turn.max())),
    }


@lru_cache(maxsize=256)
def contact_part(actor, collider):
    from pxr import PhysicsSchemaTools

    body = PhysicsSchemaTools.intToSdfPath(actor).name
    shape = PhysicsSchemaTools.intToSdfPath(collider)
    return body, "_DIP_rubber_link/" in str(shape), shape.name.startswith("Knob_")


class Kettle:
    robot = "tabletop_revotron"
    actions = ("Lift Lid", "Lower Lid")
    target = "kettle"

    def __init__(self, sim):
        from .physics import STEP

        self.sim = sim
        self.links = reporting_links(sim)
        require(len(self.links) == 66 and STEP == 1 / HZ, "Incomplete kettle physics setup")
        self.base, self.lid = (
            sim.view.create_rigid_body_view("/kettle/" + name) for name in ("base", "link_0")
        )
        self.model = sim.stage.GetPrimAtPath("/World/Objects/kettle/Model")
        self.start = self.base.get_transforms()[0].astype(float)
        self.support = sim.view.create_rigid_contact_view(
            "/kettle/link_0", ["/Table", "/kettle/base"]
        )
        self.drive = np.empty((1, 56), np.float32)
        self.ids = np.zeros(1, np.int32)
        self.previous = sim.home.copy()
        self.part = 0
        self.elbows = [sim.meta.link_names.index(f"Link4_{side}") for side in "LR"]
        self.max_elbow = 0.0
        self.depths = {}
        self.completed = 0
        self.result = None

    def show(self):
        from .physics import show_pose

        for name, view in (("base", self.base), ("link_0", self.lid)):
            show_pose(self.model.GetChild(name), view.get_transforms()[0])

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.sim.target - self.previous) * (self.part / SUBSTEPS)
        self.drive[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(self.drive, self.ids)

    def sample(self):
        """Audit each completed PhysX step, including the last step of each tick."""
        links = self.sim.hand.get_link_transforms()[0]
        self.max_elbow = np.maximum(self.max_elbow, links[self.elbows, 2].max())
        base = self.base.get_transforms()[0].astype(float)
        drift = np.linalg.norm(base[:3] - self.start[:3])
        require(drift < 0.0005 and np.linalg.norm(base[3:6]) < 0.002, "Kettle disturbed")

        heads, data = self.sim.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pad_a, knob_a = contact_part(h.actor0, h.collider0)
            b, pad_b, knob_b = contact_part(h.actor1, h.collider1)
            key = (a, b, "soft" if pad_a or pad_b else "rigid")
            start = h.contact_data_offset
            ids = range(start, start + h.num_contact_data)
            depth = max(-1000 * data[j].separation for j in ids)
            # The resting ring has many contact points. Once the support pair
            # is established only its worst penetration can change the audit.
            if a in self.links or b in self.links or key not in self.depths:
                force = 0.0
                for j in ids:
                    c = data[j]
                    force += abs(np.dot(c.impulse, c.normal)) * HZ
                if not force and depth <= 0:
                    continue
                if a in self.links or b in self.links:
                    require(not self.released, "Hand still touching after release")
                    require("base" not in (a, b), "Hand hit kettle")
                    if (pad_a and knob_b) or (pad_b and knob_a):
                        finger = a if pad_a else b
                        if finger in self.loads:
                            self.loads[finger] += force / SUBSTEPS
            self.depths[key] = max(self.depths.get(key, 0.0), depth)

        if self.released:
            loads = self.support.get_contact_force_matrix(1 / HZ)[0, :, 2]
            require(loads[self.completed] > 0.5, "Lid lost support")
            if self.checking:
                pose = self.pose()
                check = verify_seat if self.completed else verify_parked
                self.result = check(base, pose)
                self.rest.append(pose)

    def pose(self):
        return self.lid.get_transforms()[0].astype(float)

    def approach(self):
        sim = self.sim
        q = sim.home.copy()
        q[1] = [*ARM, *OPEN]
        # The circular knob is symmetric. Use a consistent wrist heading when
        # regrasping, then measure the actual orientation of the key in flight.
        offset = self.pose()[:3] - [0.013608, 0.6026558, DESK + SEAT]
        return sim.shift(q, [[0, 0, 0], offset])

    def align(self, destination, rotation, ticks, label):
        """Compensate for pad deflection about the measured lid centre."""
        sim = self.sim
        pose = self.pose()
        turn = rotation * Rotation.from_quat(pose[3:]).inv()
        palm = sim.palms(sim.target)[1, :3, 3]
        delta = destination + turn.apply(palm - pose[:3]) - palm
        q = sim.shift(sim.target, [[0, 0, 0], delta], [[0, 0, 0], turn.as_rotvec()])
        yield from sim.move(q, ticks, label)

    def motion(self, index):
        sim = self.sim
        base = self.base.get_transforms()[0].astype(float)
        rotation = Rotation.from_quat(base[3:])
        rim = base[:3] + rotation.apply([0, 0, SEAT])
        goal = PARK if index == 0 else rim
        up = np.array([0, 0, 1.0])
        reach = self.approach()
        if index == 0:
            hover = sim.shift(reach, [[0, 0, 0], 0.075 * up])
            yield from sim.move(hover, 116, "Approach")
        ready = sim.shift(reach, [[0, 0, 0], 0.004 * up])
        yield from sim.move(ready, 50, "Reach knob")
        reach[1, 7:] = TOUCH
        yield from sim.move(reach, 28, "Enclose knob")
        grip = reach.copy()
        grip[1, 7:] = GRIP
        yield from sim.move(grip, 26, "Grip")
        yield from sim.move(grip, 8, "Secure knob")

        self.carrying = True
        height = rim[2] + 0.095 - self.pose()[2]
        yield from sim.translate([[0, 0, 0], height * up], 80 if index == 0 else 112, "Lift clear")
        yield from sim.move(sim.target, 18, "Steady lid")
        require(self.pose()[2] > rim[2] + SKIRT + 0.075, "Lid did not clear the rim")
        delta = goal - self.pose()[:3]
        delta[2] = 0
        yield from sim.translate([[0, 0, 0], delta], 124, "Carry")
        yield from sim.move(sim.target, 24, "Steady lid")
        level = goal + up * (self.pose()[2] - goal[2])
        yield from self.align(level, rotation, 32, "Level lid")
        descent = goal[2] + 0.025 - self.pose()[2]
        yield from sim.translate([[0, 0, 0], descent * up], 102 if index == 0 else 72, "Descend")
        yield from sim.move(sim.target, 22, "Steady lid")
        # Stop above the skirt before correcting the residual tilt and yaw.
        label = "Align key" if index else "Centre lid"
        yield from self.align(goal + up * 0.014, rotation, 34, label)
        yield from sim.move(sim.target, 22, "Steady lid")
        # A small preload in the compliant fingertips transfers weight to
        # the supporting surface before they open.
        yield from self.align(goal - up * 0.00035, rotation, 66, "Lower lid")
        yield from sim.move(sim.target, 16, "Set down")
        load = self.support.get_contact_force_matrix(1 / HZ)[0, index, 2]
        require(load > 0.1, "Lid did not reach the support surface")

        self.carrying = False
        release = sim.target.copy()
        release[1, 7:] = TOUCH
        yield from sim.move(release, 24, "Relax grip")
        release[1, 7:] = OPEN
        release = sim.shift(release, [[0, 0, 0], up * 0.004])
        yield from sim.move(release, 24, "Release")
        self.released = True
        yield from sim.translate([[0, 0, 0], up * 0.075], 50, "Withdraw")
        if index:
            yield from sim.move(sim.home, 116, "Home")
        self.checking = True
        yield from sim.move(sim.target, 90 if index else 48, "Check rest")

    def run(self, sim, index):
        require(
            sim is self.sim and index == self.completed and index in (0, 1),
            "Set the lid aside before replacing it",
        )
        self.carrying = self.released = self.checking = False
        self.rest = []
        self.loads = {f"right_{name}_DIP_Link": 0.0 for name in ("thumb", "index", "middle")}
        for label in self.motion(index):
            self.sample()
            if self.carrying:
                require(min(self.loads.values()) > 0.2, "Lost three-finger grip on knob")
            for finger in self.loads:
                self.loads[finger] = 0.0
            self.previous = sim.target.copy()
            self.part = 0
            yield label
        self.result.update(verify_rest(self.rest, parked=index == 0))
        self.result.update(
            verify_motion(self.max_elbow, self.depths, self.links, worktops=("Table",))
        )
        self.completed += 1
