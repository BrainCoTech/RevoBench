"""Lift the rollerball with a left tripod grasp and post it in the marked well."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .tabletop.safety import reporting_links, require

BODIES = ("pen", "holder", "neighbor_pen_0", "neighbor_pen_1", "neighbor_pen_2")
CAP = (-0.073, -0.0002, 0.008)
SLOT = np.array([-0.0171, -0.0171, 0.0])
FLOOR, RIM = 0.008, 0.086

# Joint angles in radians. Reach across with the left hand so that the
# index side of the palm follows the writing point (+X) as it turns up.
# Keep the elbow forward throughout the roll, clear of the torso.
# fmt: off
PICK = (1.136353969050, -1.796328378777, -0.364463043385, -1.256898972073,
        1.101377794051, 0.900469325737, -0.427346647751)
TURN = (
    (1.000440159995, -1.790500001173, -0.372206805881, -1.495783415973,
     1.345823007027, 0.995862217539, -0.883797414064),
    (1.129027600471, -1.616454580117, -0.517064147133, -1.664060405649,
     0.740600577586, 0.907550625066, -0.214714515598),
    (1.125388187675, -1.428682748946, -0.442981223543, -1.657154270405,
     0.013260224611, 0.493649491347, 0.564997009541),
    (1.124793467731, -1.522221083158, -0.400914318187, -1.423040783511,
     -0.088548454099, 0.008506593584, 0.846216823545),
    (1.119607494293, -1.745280524860, -0.532097222586, -1.037629264925,
     0.011849473622, -0.287728026451, 0.815344002947),
)
# Thumb faces the gap between index and middle. The two shorter fingers
# curl away from the cap and stay clear of the dividers.
OPEN = (
    1.430453249483, 1.410219827870, 0.340397618902, -0.009707400171, 0.892604897089,
    -0.090437041221, 1.044585068290, 0.570982913120, 0.257503069510,
    -0.218520501681, 1.262307054014, 0.611741224876, 0.001922051876,
    -0.254, 1.28, 1.33, 1.10, -0.30, 1.16, 1.32, 1.10,
)
TOUCH = (
    1.442970823361, 1.403988769422, 0.420322213609, -0.011465870258, 0.827523158560,
    -0.053982781980, 1.296128383836, 0.067360551961, 0.456284273724,
    -0.192728702022, 1.451503854585, 0.253309892627, 0.143315078871,
)
# fmt: on


def cap_and_axis(pose):
    frame = Rotation.from_quat(pose[3:])
    return pose[:3] + frame.apply(CAP), frame.as_matrix()[:, 0]


def check_stand(current, initial):
    """Check the holder and all three loose pens against reset, including rotation."""
    delta = np.linalg.norm(current[:, :3] - initial[:, :3], axis=1)
    rotation = Rotation.from_quat(current[:, 3:])
    drift = (rotation * Rotation.from_quat(initial[:, 3:]).inv()).magnitude()
    require(rotation[0].as_matrix()[2, 2] > 0.9999, "Holder tipped")
    require(np.all(delta < 0.001) and np.all(drift < np.deg2rad(1)), "Stand or neighbor moved")


def check_seating(pen, holder):
    """Test the cap at the floor and the shaft where it crosses the rim."""
    cap, axis = cap_and_axis(pen)
    local = Rotation.from_quat(holder[3:]).inv()
    cap = local.apply(cap - holder[:3]) - SLOT
    axis = local.apply(axis)
    require(axis[2] > np.cos(np.deg2rad(18)), "Pen must stand cap down")
    require(FLOOR - 0.0005 < cap[2] < FLOOR + 0.0025, "Cap not seated on the floor")
    rim = cap + (RIM - cap[2]) * axis / axis[2]
    # A 32 mm square opening leaves about 9 mm on each side of the axis.
    require(np.max(np.abs([cap[:2], rim[:2]])) < 0.0095, "Pen outside the marked well")


class InsertPen:
    robot = "tabletop_revotron"
    actions = ("Insert Pen",)
    target = "pen"

    def __init__(self, sim):
        from .physics import BODY, STEP

        self.sim = sim
        self.previous = sim.home
        self.drive = np.empty((1, 56), np.float32)
        self.instance = np.array([0], np.int32)
        self.step = STEP
        self.views = [sim.view.create_rigid_body_view("/" + name) for name in BODIES]
        self.models = [sim.stage.GetPrimAtPath("/World/Objects/" + name) for name in BODIES]
        self.initial = self.poses()[1:]
        tips = [f"{BODY}/left_{d}_DIP_Link" for d in ("thumb", "index", "middle", "ring", "little")]
        self.contact = sim.view.create_rigid_contact_view("/pen", tips)
        links = reporting_links(sim)
        require(len(links) == 66, "Incomplete robot contact reports")
        obstacles = ["/" + name for name in BODIES[2:]]
        moving = ["/pen", *(f"{BODY}/{link}" for link in sorted(links))]
        self.neighbors = sim.view.create_rigid_contact_view(obstacles, [moving] * len(obstacles))
        self.support = sim.view.create_rigid_contact_view("/pen", ["/holder"])

    def poses(self):
        return np.stack([body.get_transforms()[0] for body in self.views])

    def show(self):
        from .physics import show_pose

        for model, pose in zip(self.models, self.poses(), strict=True):
            show_pose(model, pose)

    def forces(self):
        return np.linalg.norm(self.contact.get_contact_force_matrix(self.step)[0], axis=-1)

    def check_clearance(self):
        require(not self.neighbors.get_contact_force_matrix(self.step).any(), "Neighbor hit")
        check_stand(self.poses()[1:], self.initial)

    def before_step(self):
        # Sample the preceding contact interval and interpolate only the robot drives.
        if self.sim.clock:
            self.check_clearance()
        part = self.sim.clock % 8 + 1
        self.drive[0, self.sim.ids] = self.previous + (self.sim.target - self.previous) * (part / 8)
        self.sim.hand.set_dof_position_targets(self.drive, self.instance)
        if part == 8:
            self.previous = self.sim.target

    def lower(self, sim, height, ticks, label):
        # Correct slip about the measured cap centre. Lean slightly toward
        # the front to leave room for the fingers by the occupied rear well.
        pen, holder = self.poses()[:2]
        cap, axis = cap_and_axis(pen)
        stand = Rotation.from_quat(holder[3:])
        goal = holder[:3] + stand.apply(SLOT + [0, 0, height])
        turn = Rotation.align_vectors(stand.apply([0, -0.022, 1]), axis)[0]
        wrist = sim.palms(sim.target)[0, :3, 3]
        delta = goal + turn.apply(wrist - cap) - wrist
        q = sim.shift(sim.target, [delta, [0, 0, 0]], [turn.as_rotvec(), [0, 0, 0]])
        yield from sim.move(q, ticks, label)

    def run(self, sim, index):
        above = sim.home.copy()
        above[0] = (*TURN[0], *OPEN)
        ready = above.copy()
        ready[0, :7] = PICK
        touch = ready.copy()
        touch[0, 7:20] = TOUCH
        hold = touch.copy()
        hold[0, 9:12] += (0.09, 0.03, 0.025)
        hold[0, 13] += 0.061
        hold[0, 17] += 0.074
        yield from sim.move(above, 122, "Reach")
        yield from sim.move(ready, 78, "Lower")
        yield from sim.move(touch, 44, "Grasp")
        yield from sim.move(hold, 54, "Squeeze")
        yield from sim.move(hold, 22, "Hold")
        require(self.forces()[:3].min() > 0.1, "Incomplete tripod grasp")

        lifted = hold.copy()
        lifted[0, :7] = TURN[0]
        yield from sim.move(lifted, 80, "Lift")
        yield from sim.move(lifted, 25, "Carry")
        require(cap_and_axis(self.poses()[0])[0][2] > 0.90, "Cap did not clear the desk")
        path = CubicSpline([0, 48, 96, 144, 218], TURN, bc_type="clamped")
        for tick in range(1, 219):
            q = lifted.copy()
            q[0, :7] = path(tick)
            yield sim.step(q, "Turn" if tick <= 144 else "Approach")
        yield from sim.move(sim.target, 22, "Upright")
        yield from self.lower(sim, 0.108, 36, "Align")
        yield from self.lower(sim, 0.108, 18, "Entry")
        yield from self.lower(sim, 0.084, 42, "Insert")
        yield from self.lower(sim, 0.052, 62, "Insert")
        yield from sim.move(sim.target, 20, "In slot")
        require(self.forces()[:3].min() > 0.1, "Pen slipped during insertion")
        pen, holder = self.poses()[:2]
        cap, axis = cap_and_axis(pen)
        offset = Rotation.from_quat(holder[3:]).inv().apply(cap - holder[:3]) - SLOT
        require(
            np.max(np.abs(offset[:2])) < 0.005 and FLOOR < offset[2] < RIM and axis[2] > 0.99,
            "Cap missed the marked opening",
        )

        release = sim.target.copy()
        release[0, 7:12] = touch[0, 7:12] + 1.65 * (ready[0, 7:12] - touch[0, 7:12])
        release[0, 12:20] = touch[0, 12:20] + 0.76 * (ready[0, 12:20] - touch[0, 12:20])
        yield from sim.move(release, 53, "Release")
        yield from sim.move(release, 25, "Let go")
        yield from sim.translate([[-0.035, -0.03, 0.095], [0, 0, 0]], 76, "Withdraw")

        # Check five continuous seconds after the fingers have cleared the pen.
        start = self.poses()[0]
        for label in sim.move(sim.target, 300, "Settling"):
            pen, holder = self.poses()[:2]
            check_seating(pen, holder)
            load = self.support.get_contact_force_matrix(self.step)[0, 0]
            require(np.linalg.norm(load) > 0.05 and self.forces().max() < 0.05, "Pen not released")
            require(
                np.linalg.norm(pen[:3] - start[:3]) < 0.001
                and abs(pen[3:] @ start[3:]) > np.cos(np.deg2rad(0.5)),
                "Pen moved after release",
            )
            yield label
        self.check_clearance()
