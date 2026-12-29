"""Balance the maze between the hands and steer by measured marble motion."""

import numpy as np
from scipy.spatial.transform import Rotation as R

from .physics import BODY, STEP, show_pose

# Rim-specific inverse kinematics (arm, thumb, then four fingers, radians).
# fmt: off
OPEN = np.array([
    [0.9871689, -0.8248372, -0.5362039, -1.6912169, -1.6563502, 0.55, 0.8967309,
     1.0196778, 0.9574024, 0.8218523, 0, 0,
     -0.17449, 1.0357332, -0.0000102, 0.4125207, -0.2692639, 1.3883363, -0.144948, 0.2842299,
     -0.435352, 1.4232105, 0.0992017, 0.0451794, -0.5235899, 1.4408261, 0.0664356, 0.0569426],
    [0.9837649, -0.8255774, -0.5354422, -1.689398, -1.6740242, 0.5498584, 0.9046962,
     1.0409674, 0.9729818, 0.8022853, 0.0003785, 0.0019354,
     -0.1658588, 1.0451925, 0.0096706, 0.3797901, -0.2560268, 1.3400378, -0.0049169, 0.1875096,
     -0.4145079, 1.4324233, 0.0787024, 0.0531993, -0.521375, 1.4359788, 0.0738349, 0.0541576],
])
CLOSED = np.array([
    [0.9676085, -0.8422324, -0.5106046, -1.6860124, -1.6526008, 0.5499977, 0.9336411,
     1.0308254, 0.9671819, 0.8798009, 0.0026534, 0.0013467,
     -0.1460236, 1.0463701, 0.0257752, 0.5879917, -0.2166555, 1.3791587, -0.0386797, 0.3975207,
     -0.4354897, 1.4543121, 0.1227615, 0.1821316, -0.5235899, 1.4716155, 0.0928708, 0.1954144],
    [0.9672203, -0.8433041, -0.5119326, -1.6853827, -1.6614481, 0.5499784, 0.9380222,
     1.03913, 0.9723627, 0.8733365, 0.0000137, 0.000233,
     -0.1401667, 1.0849793, -0.05847, 0.6299032, -0.2120172, 1.3312724, 0.0942982, 0.3077749,
     -0.4285768, 1.4571762, 0.117375, 0.1839648, -0.523579, 1.4701033, 0.0928548, 0.1977954],
])
THUMB = np.array([0.9099153, 1.0157767, 0.7653647, -0.0288729, -0.0178156])
# fmt: on

# Corridor centerline and goal pocket, board-local millimetres.
ROUTE = (
    np.array(
        [
            [-42, -74],
            [-7, -73],
            [-5, -41],
            [56, -41],
            [54, 16],
            [0, 16],
            [-2, -16],
            [-66, -16],
            [-68, 44],
            [6, 44],
            [7, 77],
            [76, 77],
            [76, 62],
        ]
    )
    / 1000.0
)


class Labyrinth:
    actions = ("Lift Board", "Guide Marble", "Set Down")
    target = "labyrinth_board"

    def __init__(self, sim):
        sim.set_hand_friction(0.95, 0.85)
        self.board = sim.view.create_rigid_body_view("/board")
        self.ball = sim.view.create_rigid_body_view("/marble")
        paths = [
            f"{BODY}/{s}_{f}_{k}_Link"
            for s in ("left", "right")
            for f in ("thumb", "index", "middle", "ring", "little")
            for k in ("MCP", "PIP", "DIP")
        ]
        self.contact = sim.view.create_rigid_contact_view(["/board", "/marble"], [paths] * 2)
        self.bodies = [
            sim.stage.GetPrimAtPath("/World/Objects/" + n) for n in (self.target, "steel_marble")
        ]

    def before_step(self):
        forces = np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)
        if forces[1].sum() >= 0.05:
            raise RuntimeError("Hand touched marble")
        self.support = forces[0].reshape(2, 5, 3).sum(2)

    def show(self):
        for obj, b in zip(self.bodies, (self.board, self.ball)):
            show_pose(obj, b.get_transforms()[0])

    def state(self):
        b = self.board.get_transforms()[0]
        m = self.ball.get_transforms()[0]
        rot = R.from_quat(b[3:])
        p = rot.inv().apply(m[:3] - b[:3])
        if p[2] < 0.024:
            raise RuntimeError("Marble fell through maze")
        v = self.board.get_velocities()[0]
        u = self.ball.get_velocities()[0]
        vel = rot.inv().apply(u[:3] - v[:3] - np.cross(v[3:], m[:3] - b[:3]))
        return b[:3], rot.as_euler("xyz")[:2], p, vel

    def aim(self, sim, h, tilt):
        # Rotate both palms about the same point between the board's handles.
        p = sim.palms(sim.target)
        move = R.from_rotvec(np.r_[tilt, 0])
        goal = move.apply(self.radius) + [0, 0.47, 0.8445 + h]
        twist = (move * self.r0 * R.from_matrix(p[:, :3, :3]).inv()).as_rotvec()
        return sim.shift(sim.target, goal - p[:, :3, 3], twist)

    def run(self, sim, index):
        yield from (self.lift, self.guide, self.release)[index](sim)

    def lift(self, sim):
        # Keep the curled fingertips above the desk as the pads take the
        # weight of the rim. Retrace the elevated open pose on both exits.
        self.open = sim.shift(OPEN, [0, 0, 0.0014])
        closed = sim.shift(CLOSED, [0, 0, 0.0024])
        outside = sim.shift(self.open, [[-0.06, 0, 0.006], [0.06, 0, 0.006]])
        yield from sim.move(sim.shift(outside, [0, 0, 0.08]), 130, "Approaching")
        yield from sim.move(outside, 80, "Lowering")
        yield from sim.translate([[0.06, 0, -0.006], [-0.06, 0, -0.006]], 95, "Sliding under rim")
        yield from sim.move(closed, 78, "Gripping")
        p = sim.palms(closed)
        self.radius = p[:, :3, 3] - [0, 0.47, 0.8445]
        self.r0 = R.from_matrix(p[:, :3, :3])
        self.trim = np.zeros(2)
        for t in np.arange(1, 181) / 180:
            h = 0.088 * t**3 * (10 + t * (6 * t - 15))
            angle = self.state()[1]
            self.trim -= 0.02 * angle
            yield sim.step(self.aim(sim, h, self.trim - 0.35 * angle), "Lifting")
        if self.state()[0][2] < 0.8875 or self.support.sum(1).min() < 0.5:
            raise RuntimeError("Grip missed")

    def guide(self, sim):
        filters = np.tile(self.trim, (2, 1))
        stage = hold = 0
        contact = np.zeros((2, 5))
        for step in range(2150):
            b, angle, p, v = self.state()
            if b[2] < 0.8875:
                raise RuntimeError("Board slipped")
            contact += self.support > 0.03
            if stage < len(ROUTE) - 1 and np.linalg.norm(ROUTE[stage] - p[:2]) < 0.009:
                stage += 1
            error = ROUTE[stage] - p[:2]
            # Limit the rolling speed, then convert acceleration into roll and pitch.
            target = error * 3.8
            target *= min(1, 0.049 / max(1e-9, np.linalg.norm(target)))
            acceleration = 3.2 * (target - v[:2])
            tilt = np.array([-acceleration[1], acceleration[0]]) / 7
            if stage == len(ROUTE) - 1 and np.linalg.norm(error) < 0.0105 and p[2] < 0.030:
                hold += 1
                tilt *= 0
            else:
                hold = 0
            if hold >= 65:
                held = contact / (step + 1) > 0.65
                if not held[:, 0].all() or held[:, 1:].sum(1).min() < 3:
                    raise RuntimeError("Insufficient finger support")
                return
            self.trim += 0.006 * (tilt - angle)
            wanted = np.clip(tilt, -0.05, 0.05) + self.trim
            filters[0] += 0.23 * (wanted - filters[0])
            filters[1] += 0.23 * (filters[0] - filters[1])
            yield sim.step(self.aim(sim, 0.088, filters[1]), f"Rolling {stage + 1}/{len(ROUTE)}")
        raise RuntimeError("Marble stalled")

    def release(self, sim):
        for t in np.arange(1, 181) / 180:
            u = 1 - t**3 * (10 + t * (6 * t - 15))
            yield sim.step(self.aim(sim, 0.088 * u, self.trim * u), "Lowering")
        # Withdraw one hand at a time. The free index pad counteracts drag
        # on the opposite rail while the remaining fingers slide out.
        opened = sim.target.copy()
        opened[0] = self.open[0]
        opened[0, 7:12] = THUMB
        yield from sim.move(opened, 55, "Opening left hand")
        yield from sim.translate([[-0.066, 0, 0], [0, 0, 0]], 90, "Withdrawing left")
        yield from sim.translate([[0, 0, 0.13], [0, 0, 0]], 70, "Clearing rim")
        brace = sim.target.copy()
        brace[0] = sim.point([[-0.118, 0.473, 0.966], [0.098, 0.419, 0.8585]])[0]
        yield from sim.move(brace, 95, "Reaching over rim")
        yield from sim.translate([[0, 0, -0.108], [0, 0, 0]], 64, "Bracing board")
        opened = sim.target.copy()
        opened[1] = self.open[1]
        yield from sim.move(opened, 45, "Opening right hand")
        yield from sim.translate([[0, 0, 0], [0.068, 0, 0]], 75, "Withdrawing right")
        yield from sim.translate([[0, 0, 0.10], [0, 0, 0.09]], 65, "Releasing")
        yield from sim.move(sim.home, 120, "Returning home")
        b, _, p, _ = self.state()
        if (
            np.linalg.norm(p[:2] - ROUTE[-1]) > 0.013
            or abs(b[2] - 0.8225) > 0.012
            or np.linalg.norm(b[:2] - [0, 0.47]) > 0.04
            or self.support.sum() >= 0.5
            or any(
                np.linalg.norm(body.get_velocities()[0, :3]) >= 0.03
                for body in (self.board, self.ball)
            )
        ):
            raise RuntimeError("Board or marble did not settle")
