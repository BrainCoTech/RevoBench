"""Sweep three paper balls over a dustpan lip with the Public RevoTron hands."""

from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import CubicSpline

from ..motion import joint_spline
from .safety import reporting_links, require, verify_motion
from .verify_sweep import (
    BODIES,
    GRIP_LINKS,
    ORIGIN,
    RATE,
    SUBSTEPS,
    check,
    verify_heights,
)

SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little", "palm")

# Fixed-start IK solutions in joint_names order (rad). The right arm
# traverses the mouth at nearly constant palm attitude, with a smooth reversal.
# fmt: off
HOME = np.array([1.8300000646376002, -1.1199999864419303, -1.8300000646376002, -2.0499999407054657, 0.0,
 0.22999999602684235, 0.0, 0.3499999874407248, 0.2799999966104826, 0.10000000116728047,
 0.1300000031819403, 0.08000000259830006, 0.0, 0.22999999602684235, 0.2799999966104826,
 0.10999999629058148, 0.0, 0.22999999602684235, 0.2799999966104826, 0.10999999629058148, 0.0,
 0.22999999602684235, 0.2799999966104826, 0.10999999629058148, 0.0, 0.22999999602684235,
 0.2799999966104826, 0.10999999629058148])
OPEN = np.array([[1.7209371613077795, 1.335579860148624, 0.5430529962225186, -0.11746498120305914,
  -0.013155130868712948, -0.015203555686571366, 1.0459395331420362, 0.08643783872955418,
  0.05158677884752594, -0.06642814162315196, 1.0325720770057407, 0.47392028289368876,
  -0.30617137697293356, -0.1053857719057955, 1.0052016065194944, 0.439821488139696,
  -0.23807020288300113, -0.11218474636159001, 0.9606044389635372, 0.1439979358299497,
  0.07091343991811908],
 [1.727645018083059, 1.4007052645525935, 0.5489315768389735, -0.07652859701038428,
  -0.09882021748343171, 0.06461367683009164, 1.0444546328935798, 0.08080478053816403,
  0.026451707934059474, 0.041094594499651735, 1.0347639964620388, 0.4504884160700001,
  -0.2799138759889697, -0.005530125285402769, 1.000811498438491, 0.4164132362692271,
  -0.1976760605442842, -0.03607222116805166, 0.9497480979117675, 0.15906187402512495,
  0.07383913218622118]])
HOLD = np.array([[1.7209371613077795, 1.335579860148624, 0.8080529962225186, -0.11746498120305914,
  -0.013155130868712948, -0.015203555686571366, 1.2809395331420361, 0.08643783872955418,
  0.05158677884752594, -0.06642814162315196, 1.2675720770057406, 0.47392028289368876,
  -0.30617137697293356, -0.1053857719057955, 1.2402016065194943, 0.439821488139696,
  -0.23807020288300113, -0.11218474636159001, 1.1956044389635372, 0.1439979358299497,
  0.07091343991811908],
 [1.727645018083059, 1.4007052645525935, 0.8139315768389735, -0.07652859701038428,
  -0.09882021748343171, 0.06461367683009164, 1.2794546328935796, 0.08080478053816403,
  0.026451707934059474, 0.041094594499651735, 1.2697639964620386, 0.4504884160700001,
  -0.2799138759889697, -0.005530125285402769, 1.235811498438491, 0.4164132362692271,
  -0.1976760605442842, -0.03607222116805166, 1.1847480979117675, 0.15906187402512495,
  0.07383913218622118]])
ARMS = np.array([[[1.274294294547998, -1.0962846606006895, -0.9792758117490522, -1.8759818350344308, 1.15514568216966,
   0.6387196085072078, -0.6769446356856911],
  [1.3299760983913673, -1.1290700888543967, -0.9756903800757116, -1.779656678128881,
   1.1341047557544062, 0.601416953152112, -0.5366570807560281],
  [1.3514807491088883, -1.148551686837468, -0.9740777344637785, -1.722837556125511, 1.123448111048655,
   0.579914246005142, -0.46625717133146993],
  [1.3509590451233078, -1.1479988175184817, -0.9741222409883015, -1.7244553419478603,
   1.1237379572756145, 0.5805185752446983, -0.468164085429813]],
 [[1.3082934373683675, -1.0053614472287098, -1.0407536947289568, -1.896162614576596,
   1.0425929427388112, 0.5911719287184763, -0.6286704094917154],
  [1.3593863450587187, -1.0416716520501468, -1.0298639344187739, -1.7998665514039487,
   1.0335512899116124, 0.5510327839856943, -0.49774791446645894],
  [1.3784359805485977, -1.0627874268964914, -1.0242032069987765, -1.7431268883927453,
   1.0289173522923156, 0.5283566704711362, -0.43208707816660347],
  [1.3792632560940963, -1.0638864593097082, -1.023919705967673, -1.7401546618616137,
   1.0286855670801776, 0.527186517806972, -0.42882270611842355]]])
STROKE = np.array([[1.3792632722322162, -1.063886476679776, -1.02391972288535, -1.7401546308071383, 1.028685544435856,
  0.5271864727434782, -0.4288226113915895],
 [1.376566788708373, -1.068818337250689, -1.019013860551997, -1.739319392742349, 1.0331886903697283,
  0.5317328602204999, -0.43073527022189556],
 [1.3690982299157988, -1.0825927249505112, -1.0055125259189825, -1.7366218202032944,
  1.0456080191207404, 0.5441733392013727, -0.4359636964249478],
 [1.3577780787695153, -1.103766457398262, -0.985291654065679, -1.7314653946295175, 1.064225914030949,
  0.5626246740860971, -0.4436633267544683],
 [1.3435502475143817, -1.1309152675407874, -0.9602977916018322, -1.7231647128125474,
  1.0872257614676275, 0.585179546732632, -0.4529179231672077],
 [1.327401291629922, -1.1625323858836718, -0.9325168033819816, -1.711270710818155, 1.1127280636531298,
  0.6100010842860355, -0.4627883155078924],
 [1.3103491260597537, -1.1969590198857025, -0.9039014252478658, -1.6958013650391228,
  1.1388724129174035, 0.6353918000456922, -0.4723804892575476],
 [1.2934123371780575, -1.2323439700084868, -0.876272835957374, -1.6773783416122772,
  1.1639319811948894, 0.6598382643508635, -0.48093192020525677],
 [1.2775766332015053, -1.2666293548616334, -0.8512274673618466, -1.657272131255807,
  1.1864268450059987, 0.6820318340906558, -0.4879013810216854],
 [1.2637730866494186, -1.297561423178263, -0.8300828540322288, -1.6373588204308884, 1.205196131217059,
  0.7008635684837261, -0.4930358889368898],
 [1.2528757048132937, -1.3227279156245624, -0.8138876974354193, -1.619988625934766,
  1.2193930409940115, 0.7153897912046724, -0.49638014355084353],
 [1.2457208566336762, -1.3396292715141296, -0.8035134843266635, -1.6077604805447352,
  1.2283844874519516, 0.7247599584499317, -0.49819562114409793],
 [1.2431438324068462, -1.3457895345172401, -0.7998299966618677, -1.6031935698843356,
  1.2315520711994092, 0.7281016721824841, -0.4987695496063115]])
CLIMB = np.array([0.01141240232628693, 0.002083794546261508, -0.019172670065636388, -0.009047914688421477,
 -0.02473700522251665, -0.012580942174848286, 0.0142869383684327])
# fmt: on


def plan(robot):
    require(np.allclose(robot.home, HOME, atol=1e-6), "Unexpected robot home")
    ready, midway, down, grip = [
        np.column_stack((arm, fingers))
        for arm, fingers in zip(ARMS.transpose(1, 0, 2), (OPEN, OPEN, OPEN, HOLD), strict=True)
    ]
    reach = joint_spline(np.tile(HOME, (2, 1)), (105, ready))
    align = joint_spline(ready, (25, midway), (22, down))
    close = joint_spline(down, (29, grip))
    stroke = np.tile(grip, (108, 1, 1))
    stroke[:, 1, :7] = CubicSpline(np.arange(0, 109, 9), STROKE, bc_type="clamped")(
        np.arange(1, 109)
    )
    # Roll the leading tuft edge onto the ramp after the last crossing.
    u = np.clip((np.arange(108) - 65) / 8, 0, 1)
    stroke[:, 1, :7] += (u * u * (3 - 2 * u))[:, None] * CLIMB
    phases = [
        ("Reach", reach),
        ("Align", align),
        ("Grip", close),
        ("Brace", [grip] * 10),
        ("Sweep", stroke),
        ("Withdraw brush", stroke[::-1]),
        ("Retain", [grip] * 68),
        ("Release", close[::-1]),
        ("Lift hands", align[::-1]),
        ("Return", reach[::-1]),
    ]
    commands = [(label, q.ravel()) for label, group in phases for q in group]
    commands[-1] = ("Return", np.tile(HOME, 2))
    q = np.stack([row for _, row in commands]).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((q >= low) & (q <= high)), "Joint limit")
    require(np.max(abs(np.diff(q, axis=0))) * RATE < 2, "Joint speed")

    return commands


@lru_cache(maxsize=256)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = str(PhysicsSchemaTools.intToSdfPath(actor)).split("/")[-1]
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    rubber = "_DIP_rubber_link/" in path
    piece = path.split("/")[-1]
    # Each nylon bundle is a distinct convex collider. Only their front
    # faces can contribute to the direct-drive test in verify_sweep.
    if name == "brush" and piece.startswith("bristles_"):
        piece = "bristles"
    return (
        "desk" if name == "Table" else name,
        rubber,
        piece,
    )


class Sweep:
    robot = "tabletop_revotron"
    actions = ("Sweep into Pan",)
    target = "Dustpan + brush"

    def __init__(self, robot):
        from ..physics import STEP

        require(STEP == 1 / (RATE * SUBSTEPS), "Expected 480 Hz physics")
        self.robot = robot
        # Preserve the shell finish while capping the rubber grip.
        materials = robot.hand.get_material_properties()
        materials[..., :2] = np.minimum(materials[..., :2], (0.95, 0.85))
        robot.hand.set_material_properties(materials, np.zeros(1, np.int32))
        self.robot_links = reporting_links(robot)
        require(len(self.robot_links) == 66, "Incomplete robot reporting")
        self.elbows = [robot.meta.link_names.index("Link4_" + side) for side in "LR"]
        self.grip_links = [robot.meta.link_names.index(name) for name in GRIP_LINKS]
        self.palms = [robot.meta.link_names.index(side + "_hand_base_link") for side in SIDES]
        self.objs = [robot.stage.GetPrimAtPath("/World/Objects/" + name) for name in BODIES]
        self.meshes = [
            np.vstack(
                [np.asarray(p.GetAttribute("points").Get(), float) for p in obj.GetChildren()]
            )
            for obj in self.objs
        ]
        self.views = [robot.view.create_rigid_body_view("/" + name) for name in BODIES]
        require(all(v.count == 1 for v in self.views), "Missing rigid body")
        self.masses_kg = [float(v.get_masses().item()) for v in self.views]
        self.com_mm = np.stack([v.get_coms()[0, :3] for v in self.views]) * 1000
        self.plan = plan(robot)
        self.result = None
        self.frames = []
        self.peak = np.zeros((2, 6))
        self.pair_depth = defaultdict(float)
        self.max_elbow = 0.0
        self.report_count = 0
        self.read()

    def read(self):
        self.poses = np.stack([v.get_transforms()[0] for v in self.views])

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        for obj, matrix in zip(self.objs, matrices(self.poses), strict=True):
            obj.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        tick = len(self.frames)
        if tick:
            q = self.plan[tick][1]
            target = q + (self.plan[tick - 1][1] - q) * (1 - self.part / SUBSTEPS)
            command = np.empty((1, 56), np.float32)
            command[0, self.robot.ids] = target.reshape(2, 28)
            self.robot.hand.set_dof_position_targets(command, np.zeros(1, np.int32))

    def sample(self):
        """Read each fetched PhysX substep once, including the eighth."""
        from ..physics import STEP

        self.read()
        row = self.row
        row.poses[self.part - 1] = self.poses
        links = self.robot.hand.get_link_transforms()[0]
        row.right_grip[self.part - 1] = links[self.grip_links, :3]
        row.palms[self.part - 1] = links[self.palms]
        elbow = float(links[self.elbows, 2].max())
        require(np.isfinite(elbow), "Invalid elbow pose")
        self.max_elbow = max(self.max_elbow, elbow)
        row.elbow = max(row.elbow, elbow)
        heads, data = self.robot.sim.get_contact_report()
        self.report_count += 1
        for header in heads:
            if not header.num_contact_data:
                continue
            a, pad_a, ca = decode(header.actor0, header.collider0)
            b, pad_b, cb = decode(header.actor1, header.collider1)
            kind = "soft" if pad_a or pad_b else "rigid"
            start = header.contact_data_offset
            for j in range(start, start + header.num_contact_data):
                contact = data[j]
                n, impulse = contact.normal, contact.impulse
                f = abs(sum(impulse[k] * n[k] for k in range(3))) / STEP
                depth = -1000 * contact.separation
                require(np.isfinite(f) and np.isfinite(depth), "Invalid contact")
                if f < 1e-6 and depth <= 0:
                    continue
                pair = (a, b, kind)
                self.pair_depth[pair] = max(self.pair_depth[pair], depth)
                xyz = (np.array(contact.position) - ORIGIN) * 1000
                row.contacts.append((self.part, a, b, kind, f, depth, *xyz, *n, ca, cb))
                for link, other in ((a, b), (b, a)):
                    if link in self.robot_links and other in BODIES:
                        side, _, rest = link.partition("_")
                        digit = rest.partition("_")[0]
                        if side in SIDES:
                            zone = digit if digit in DIGITS else "palm"
                            row.loads[SIDES.index(side), DIGITS.index(zone)] += f / SUBSTEPS

    def step(self):
        label, q = self.plan[len(self.frames)]
        self.part = 0
        self.row = SimpleNamespace(
            label=label,
            poses=np.empty((SUBSTEPS, len(BODIES), 7), np.float32),
            right_grip=np.empty((SUBSTEPS, len(GRIP_LINKS), 3), np.float32),
            palms=np.empty((SUBSTEPS, 2, 7), np.float32),
            loads=np.zeros((2, 6)),
            elbow=0.0,
            contacts=[],
        )
        self.robot.step(q.reshape(2, 28), label)
        self.sample()
        self.frames.append(self.row)
        self.peak = np.maximum(self.peak, self.row.loads)
        return self.row

    def verify(self):
        require(
            len(self.frames) == len(self.plan) and self.report_count == SUBSTEPS * len(self.frames),
            "Incomplete sweep",
        )
        motion = verify_motion(self.max_elbow, self.pair_depth, self.robot_links)
        require(
            np.allclose(self.masses_kg, [0.110, 0.080, 0.0009, 0.0012, 0.0008], atol=1e-7, rtol=0),
            "Runtime masses differ from calibration",
        )
        return {
            **check(self.frames, self.com_mm, self.robot_links),
            "mesh_min_height_mm": verify_heights(
                np.concatenate([row.poses for row in self.frames]), self.meshes
            ),
            "safety": motion,
        }

    def run(self, sim, index):
        if sim is not self.robot or index != 0 or self.frames:
            raise RuntimeError("Reset the scene first")
        for _ in self.plan:
            yield self.step().label
        self.result = self.verify()
