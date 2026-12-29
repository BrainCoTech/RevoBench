"""Tripod grasps and measured alignment of the peg and pipette."""

import numpy as np
from scipy.spatial.transform import Rotation

from .physics import BODY, STEP, show_pose


class _Insertion:
    fixture_limit = 0.1

    def __init__(self, sim):
        path = "/" + self.target
        self.tool = sim.view.create_rigid_body_view(path)
        self.obj = sim.stage.GetPrimAtPath("/World/Objects" + path)
        links = [
            f"{BODY}/{name}"
            for name in sim.meta.link_names
            if name.startswith("left_") or name.endswith("_L")
        ]
        self.grip = sim.view.create_rigid_contact_view(path, [*links, self.fixtures[0]])
        # The fixed bodies report contacts against every link, including the forearm.
        walls = ["/Table", *self.fixtures]
        self.clearance = sim.view.create_rigid_contact_view(walls, [links] * len(walls))
        self.fingers = [
            [links.index(f"{BODY}/left_{finger}_{part}_Link") for part in ("MCP", "PIP", "DIP")]
            for finger in ("thumb", "index", "middle")
        ]

    def show(self):
        show_pose(self.obj, self.tool.get_transforms()[0])

    def before_step(self):
        forces = np.linalg.norm(self.grip.get_contact_force_matrix(STEP)[0], axis=-1)
        walls = np.linalg.norm(self.clearance.get_contact_force_matrix(STEP), axis=-1)
        if not (walls[0].max() < 0.5 and walls[1:].max() < 0.1 and forces[-1] < self.fixture_limit):
            raise RuntimeError("Insertion path obstructed")
        self.forces = forces[:-1]

    def pose(self):
        pose = self.tool.get_transforms()[0]
        return pose[:3], Rotation.from_quat(pose[3:])

    def support(self):
        return self.forces[self.fingers].sum(axis=1)

    def pickup(self, sim, opened, closed):
        above = sim.shift(opened, [[0, 0, 0.12], [0, 0, 0]])
        yield from sim.move(above, 95, "Reaching")
        yield from sim.move(opened, 86, "Lowering")
        yield from sim.move(closed, 70, "Grasping")
        yield from sim.move(closed, 25, "Holding")
        if self.support().min() < 0.5:
            raise RuntimeError("Incomplete grasp")
        yield from sim.translate([[0, 0, 0.11], [0, 0, 0]], 84, "Lifting")
        yield from sim.move(sim.target, 40, "Steadying")
        if self.pose()[0][2] < 0.90:
            raise RuntimeError("Object slipped")

    def align(self, sim, center, goal, turn, ticks, label):
        # Rotate the wrist about the measured tool origin as the hand advances.
        radius = sim.palms(sim.target)[0, :3, 3] - center
        delta = goal - center + turn.apply(radius) - radius
        q = sim.shift(sim.target, [delta, [0, 0, 0]], [turn.as_rotvec(), [0, 0, 0]])
        yield from sim.move(q, ticks, label)
        yield from sim.move(sim.target, 16, "Steadying")


class InsertPeg:
    """Lift the upright bar, turn it through 90 degrees and feed the horizontal socket."""

    robot = "tabletop_revotron"
    actions = ("Insert Peg",)
    target = "peg"
    tips = ("left_thumb_DIP_Link", "left_index_DIP_Link", "left_middle_DIP_Link")

    def __init__(self, sim):
        from .tabletop.safety import reporting_links

        self.sim = sim
        self.links = reporting_links(sim)
        self.elbows = [sim.meta.link_names.index(name) for name in ("Link4_L", "Link4_R")]
        self.wrist = sim.meta.link_names.index("left_hand_base_link")
        self.tool = sim.view.create_rigid_body_view("/peg")
        self.hole = sim.view.create_rigid_body_view("/hole")
        self.peg_model = sim.stage.GetPrimAtPath("/World/Objects/peg")
        self.jig_model = sim.stage.GetPrimAtPath("/World/Objects/hole")
        self.previous = sim.home.copy()
        self.command = np.empty((1, 56), np.float32)
        self.instance = np.zeros(1, np.int32)
        self.shapes = {}
        self.depth = {}
        self.max_elbow = 0
        self.carrying = False
        self.checking = False

    def show(self):
        show_pose(self.peg_model, self.tool.get_transforms()[0])
        show_pose(self.jig_model, self.hole.get_transforms()[0])

    def shape(self, actor, collider):
        from pxr import PhysicsSchemaTools

        if collider not in self.shapes:
            name = PhysicsSchemaTools.intToSdfPath(actor).name
            path = str(PhysicsSchemaTools.intToSdfPath(collider))
            self.shapes[collider] = name, "_DIP_rubber_link/" in path, path.rsplit("/", 1)[-1]
        return self.shapes[collider]

    def observe(self):
        """Accumulate the measured loads and worst overlap after every PhysX fetch."""
        poses = self.sim.hand.get_link_transforms()[0]
        self.max_elbow = max(self.max_elbow, poses[self.elbows, 2].max())
        loads = np.zeros(3)
        held = table = lower = upper = 0.0
        heads, data = self.sim.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pad_a, part_a = self.shape(h.actor0, h.collider0)
            b, pad_b, part_b = self.shape(h.actor1, h.collider1)
            pair = (a, b, "soft" if pad_a or pad_b else "rigid")
            start = h.contact_data_offset
            for i in range(start, start + h.num_contact_data):
                point = data[i]
                force = abs(sum(point.impulse[k] * point.normal[k] for k in range(3))) / STEP
                depth = -1000 * point.separation
                if force < 1e-6 and depth <= 0:
                    continue
                self.depth[pair] = max(self.depth.get(pair, 0), depth)
                if a == "peg" or b == "peg":
                    other = b if a == "peg" else a
                    if other in self.tips:
                        loads[self.tips.index(other)] += force
                    if other in self.links:
                        held += force
                    if other == "Table":
                        table += force
                    if other == "hole":
                        wall = part_b if a == "peg" else part_a
                        if wall == "wall1":
                            lower += force
                        elif wall == "wall3":
                            upper += force
        if self.carrying and loads.min() < 0.1:
            raise RuntimeError("Lost three-finger support")
        if self.checking:
            peg = self.tool.get_transforms()[0]
            hole = self.hole.get_transforms()[0]
            if not self.seated(peg, hole, held, table, lower, upper):
                raise RuntimeError("Peg not seated")
            if np.linalg.norm(peg[:3] - self.rest[:3]) >= 0.002 or abs(
                peg[3:] @ self.rest[3:]
            ) < np.cos(0.01):
                raise RuntimeError("Peg moved after release")

    def before_step(self):
        sim = self.sim
        if sim.clock:
            self.observe()
        # Interpolate only the robot's 60 Hz joint targets over the eight substeps.
        part = sim.clock % 8 + 1
        self.command[0, sim.ids] = self.previous + (sim.target - self.previous) * (part / 8)
        sim.hand.set_dof_position_targets(self.command, self.instance)
        if part == 8:
            self.previous = sim.target

    @staticmethod
    def fits(peg, hole, *, entry=False):
        """Test both ends of the straight section in the moving socket frame."""
        base = Rotation.from_quat(hole[3:]).inv()
        center = base.apply(peg[:3] - hole[:3])
        rotation = base * Rotation.from_quat(peg[3:])
        axis = rotation.apply([0, 0, 1])
        if base.as_matrix()[0, 2] < 0.999 or axis[2] < 0.995:
            return False
        # Test from chamfer to chamfer. Gravity tilts the overhung tail
        # down until the tip bears on the roof and the mouth on the underside.
        rim = center + rotation.apply(
            [[x, y, -0.0991] for x in (-0.02, 0.02) for y in (-0.02, 0.02)]
        )
        mouth = rim + (0.0371 - rim[:, 2:]) * axis / axis[2]
        if entry:
            # Project the square through the entire bore before making contact.
            far = mouth - 0.0742 * axis / axis[2]
            clear = np.abs(np.vstack((mouth, far))[:, :2]).max() < 0.023
            return clear and axis[2] > 0.999 and 0.038 < rim[:, 2].min() < 0.05
        depth = 0.038 - center[2] + 0.1 * axis[2]
        # The complete amber band (67–71 mm from the end) must pass the face.
        band = rim + 0.0701 * axis
        # Allow 0.05 mm for numerical contact error at the two bearing faces.
        clear = np.abs(np.vstack((rim, mouth))[:, :2]).max() <= 0.02305
        return clear and band[:, 2].max() < 0.038 and depth <= 0.076

    @classmethod
    def seated(cls, peg, hole, hand_force, table_force, lower_force, upper_force):
        return (
            hand_force == table_force == 0
            and lower_force > 0.5
            and upper_force > 0.05
            and cls.fits(peg, hole)
        )

    def advance(self, depth, ticks, label, height=0, tilt=0):
        # Local +X is up and -Z runs into the socket. Turn about the measured
        # peg centre so the fingertip pinch stays loaded throughout the roll.
        sim = self.sim
        peg = self.tool.get_transforms()[0]
        hole = self.hole.get_transforms()[0]
        base = Rotation.from_quat(hole[3:])
        goal = base * Rotation.from_euler("y", tilt, degrees=True)
        turn = (goal * Rotation.from_quat(peg[3:]).inv()).as_rotvec()
        travel = hole[:3] + base.apply([height, 0, 0.138 - depth]) - peg[:3]
        radius = sim.palms(sim.target)[0, :3, 3] - peg[:3]
        last = 0
        for t in np.arange(1, ticks + 1) / ticks:
            u = t**3 * (10 + t * (6 * t - 15))
            delta = u - last
            angle = turn * delta
            new = Rotation.from_rotvec(angle).apply(radius)
            shift = travel * delta + new - radius
            q = sim.shift(sim.target, [shift, [0, 0, 0]], [angle, [0, 0, 0]])
            yield sim.step(q, label)
            last, radius = u, new
        yield from sim.move(sim.target, 10, "Steadying")

    def run(self, sim, index):
        from .tabletop.safety import verify_motion

        # Pinch just below the balance point. The index leads the middle into
        # the turn. The thumb opposes both pads, ring and little trail the grip.
        opened = sim.home.copy()
        opened[0, :7] = (1.515751, -0.593009, -0.865148, -1.328992, -0.999561, -0.661512, -0.462287)
        opened[0, 7:12] = (1.596893, 1.423991, 0.236608, 0.427558, 0.404340)
        opened[0, 12:16] = (-0.075193, 0.448841, 0.735881, 0.490501)
        opened[0, 16:20] = (-0.153438, 0.613942, 0.657499, 0.332939)
        opened[0, 20:] = (-0.18, 0.435, 0.65, 0.595, -0.205, 0.4, 0.485, 0.59)
        closed = opened.copy()
        closed[0, [9, 13, 17]] = (0.455, 0.66, 0.81)

        approach = Rotation.from_quat(self.tool.get_transforms()[0, 3:]).apply([0.078, 0, -0.032])
        beside = sim.shift(opened, [approach, [0, 0, 0]])
        above = sim.shift(beside, [[0, 0, 0.14], [0, 0, 0]])
        yield from sim.move(above, 76, "Reaching")
        yield from sim.move(beside, 52, "Lowering")
        yield from sim.move(opened, 62, "Approaching")
        yield from sim.move(closed, 52, "Grasping")
        yield from sim.move(closed, 18, "Holding")
        start = self.tool.get_transforms()[0].copy()
        wrist = Rotation.from_quat(sim.hand.get_link_transforms()[0, self.wrist, 3:])
        self.carrying = True
        yield from sim.translate([[0, 0, 0.08], [0, 0, 0]], 65, "Lifting")
        yield from sim.move(sim.target, 15, "Steadying")
        if self.tool.get_transforms()[0, 2] - start[2] < 0.07:
            raise RuntimeError("Peg slipped during pickup")
        yield from self.advance(-0.04, 120, "Turning")
        yield from self.advance(-0.014, 36, "Aligning")
        yield from self.advance(-0.006, 24, "Aligning")
        peg = self.tool.get_transforms()[0]
        turn = Rotation.from_quat(start[3:]).inv() * Rotation.from_quat(peg[3:])
        aligned = Rotation.from_quat(sim.hand.get_link_transforms()[0, self.wrist, 3:])
        angle = np.rad2deg((aligned * wrist.inv()).magnitude())
        if not 87 < angle < 93 or abs(turn.as_matrix()[2, 2]) > 0.05:
            raise RuntimeError("Incomplete quarter turn")
        if not self.fits(peg, self.hole.get_transforms()[0], entry=True):
            raise RuntimeError("Peg did not turn square to the socket")
        yield from self.advance(0.034, 46, "Inserting")
        yield from self.advance(0.074, 52, "Inserting")
        # Transfer the weight to the two bearing faces before opening the pinch.
        yield from self.advance(0.074, 38, "Seating", -0.0048, -4.25)
        if not self.fits(self.tool.get_transforms()[0], self.hole.get_transforms()[0]):
            raise RuntimeError("Peg missed the depth mark")

        self.carrying = False
        release = sim.target.copy()
        release[0, 7:] = opened[0, 7:]
        yield from sim.move(release, 48, "Releasing")
        yield from sim.translate([[-0.102, 0.034, 0.10], [0, 0, 0]], 78, "Withdrawing")
        self.rest = self.tool.get_transforms()[0].copy()
        self.checking = True
        yield from sim.move(sim.target, 120, "Checking fit")
        self.observe()
        self.result = verify_motion(
            self.max_elbow, self.depth, self.links, worktops=("Table", "hole")
        )
        self.result["wrist_turn_deg"] = float(angle)


class InsertPipette(_Insertion):
    robot = "tabletop_revotron"
    actions = ("Insert Pipette",)
    target = "pipette"
    fixture_limit = 1e-6  # Reject even a light brush against the glass.
    fixtures = ("/glassware", "/Stand", "/Rest0", "/Rest2")

    def __init__(self, sim):
        from .lab_motion import LabMotion

        super().__init__(sim)
        self.motion = LabMotion(sim)
        self.flask = sim.view.create_rigid_body_view("/glassware")
        self.bottle = sim.stage.GetPrimAtPath("/World/Objects/glassware")
        self.checking = False

    def show(self):
        super().show()
        show_pose(self.bottle, self.flask.get_transforms()[0])

    def rim(self):
        flask = self.flask.get_transforms()[0]
        axis = Rotation.from_quat(flask[3:]).apply([0, 0, 1])
        return flask[:3] + 0.1358 * axis, axis

    @staticmethod
    def fits(tip, axis, mouth, normal):
        depth = np.dot(mouth - tip, normal)
        radial = tip - mouth + depth * normal
        if not (0.04 < depth < 0.06 and np.linalg.norm(radial) < 0.01):
            return False
        cosine = np.dot(axis, normal)
        if cosine <= np.cos(np.deg2rad(10)) or normal[2] < 0.999:
            return False
        # Project the whole shaft through the lip, including its tilted radius.
        at_lip = tip + (depth / cosine) * axis
        return np.linalg.norm(at_lip - mouth) + 0.0068 / cosine < 0.0214

    def before_step(self):
        super().before_step()
        if self.checking:
            tip, rotation = self.pose()
            if not self.fits(tip, rotation.apply([1, 0, 0]), *self.rim()):
                raise RuntimeError("Pipette missed opening")
            if self.support().min() <= 0.02:
                raise RuntimeError("Pipette slipped")
        self.motion.before_step()

    def run(self, sim, index):
        # Oppose the thumb between separated index and middle pads on the bulb.
        # The two trailing fingers stay clear of both the palm and the stem.
        closed = sim.home.copy()
        closed[0, :7] = (1.6545937, -0.7228028, -1.1807627, -2.0899418, 0.7866713, 0.3890122, -0.6179096)
        closed[0, 7:12] = (1.367454, 1.311044, 0.647, -0.043783, 0.804785)
        closed[0, 12:16] = (0.032527, 0.945, 0.603392, 0.44341)
        closed[0, 16:20] = (-0.059585, 1.071, 0.826592, 0.14594)
        closed[0, 20:] = (-0.025, 1.411, 1.35, 1.17, -0.12, 1.41, 1.33, 1.15)
        opened = closed.copy()
        opened[0, [9, 13, 17]] -= [0.16, 0.19, 0.20]
        yield from self.pickup(sim, opened, closed)

        turn = sim.target.copy()
        turn[0, :7] = (1.2434951, -1.0385435, -0.903227, -1.6978674, -0.431479, -0.1120617, 0.4520803)
        yield from sim.move(turn, 170, "Turning")
        yield from sim.move(sim.target, 25, "Steadying")
        for h, ticks in ((0.0457, 55), (0.0457, 30), (0.0017, 44), (-0.05, 55), (-0.05, 28)):
            mouth, normal = self.rim()
            tip, rotation = self.pose()
            axis = rotation.apply([1, 0, 0])
            correction = Rotation.align_vectors(normal, axis)[0]
            label = "Aligning" if h > 0.01 else "Inserting"
            yield from self.align(sim, tip, mouth + h * normal, correction, ticks, label)

        # Require support and 40–60 mm insertion on every substep for two seconds.
        self.checking = True
        yield from sim.move(sim.target, 120, "Checking fit")
        self.before_step()
        self.result = self.motion.verify()
