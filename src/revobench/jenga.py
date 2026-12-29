"""Find the loose block by touch, pull it out and stand it on the tower."""

from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from pxr import Sdf, Usd
from scipy.spatial.transform import Rotation

from .tabletop.safety import reporting_links, require

SCENE = "pull_jenga_block"
MODELS = Path(__file__).with_name("models")
DEFAULT_SLOT = "b_3_1"
SLOTS = (DEFAULT_SLOT, "b_3_0")

# The origins of the USD bodies are at the centres of the lower faces.
HALF_THICKNESS = 0.0102
TOP = np.array([0.0, 0.52, 1.022])
STILL = (0, 0, 0)
FOLDED = (-0.12, 1.35, 1.4, 0.9) * 2
SUBSTEPS = 8

# Right hand. Probe with the broad part of the pad, then straighten the
# index along the slot. The folded little finger stays clear of the table.
PROBE = (1.54652, -0.95613, -0.94036, -1.88472, -0.48537, 0.50636, 0.18047)
PUSH = (
    1.179365453,
    -0.763439985,
    -0.727998652,
    -1.560062759,
    -0.601753726,
    0.325754513,
    -0.398570754,
)
THUMB = (0.45, 0.85, 0.4, 0.35, 0.35)
POINT = (0.522, 0.16, 0.11, -0.29)
TUCK = (0, 1.41, 1.35, 0.75, 0, 1.45, 1.35, 0.75, 0, 1.53, 1.35, 0.75)

# Left palm poses (translation, xyzw) in the horizontal and upright grasp
# frames. Finger postures are ordered thumb, index, middle.
RECEIVE = (1.563076, -1.367508, -1.263061, -1.63019, 0.372479, 0.277436, -0.17654)
# fmt: off
# On the short exposed end the thumb opposes two pads straddling the
# upper and lower edges. Regrip farther along the sides before lifting.
EDGE = (-0.178533, -0.090928, 0.0685571)
EDGE_ROT = (0.6909467, -0.3846017, -0.0249735, -0.6115967)
EDGE_OPEN = (
    1.29441, 1.0885573, 0.6727886, 0.2859374, 0.3834943,
    -0.1558037, 0.1949283, 1.0642096, 0.3442155,
    -0.1290023, 0.571362, 0.5505083, 0.5291921,
)
EDGE_GRIP = (
    1.2994847, 1.1137656, 0.7849778, 0.1947577, 0.313786,
    -0.1565331, 0.2374318, 1.1163259, 0.2924234,
    -0.1323356, 0.617969, 0.5787515, 0.4905528,
)
GRASP = (-0.1575849, -0.0800721, 0.0379287)
WRIST = (0.7013006, -0.2728101, 0.0298914, -0.65792)
OPEN = (
    1.4673026, 1.1080707, -0.0014532, 1.1620576, -0.0640801,
    -0.1595607, 0.954032, -0.0156258, 0.7304486,
    -0.1577971, 0.4103045, 1.5971013, -0.1335317,
)
GRIP = (
    1.4526299, 1.1242911, 0.1240675, 1.1124407, -0.1189411,
    -0.166787, 1.0297611, -0.0087951, 0.6967607,
    -0.1804933, 0.5245766, 1.5901004, -0.2050135,
)
TOP_POS = (-0.1305054, -0.0911125, 0.0539814)
TOP_ROT = (0.6911306, -0.3448656, -0.006839, -0.6351059)
SPREAD = (
    1.2183303, 1.0045744, 0.5588541, 0.460625, 0.2657049,
    -0.0709484, 0.2816708, 0.9379082, 0.4622524,
    -0.0766041, 0.6471219, 0.4542314, 0.5483112,
)
PINCH = (
    1.2204253, 1.0456903, 0.7176785, 0.3210739, 0.1984798,
    -0.0636255, 0.3399353, 1.0094481, 0.393814,
    -0.0761013, 0.7125099, 0.4926192, 0.4970686,
)
# fmt: on


def loose_slot(*, slot=None, seed=None):
    """Resolve a benchmark setting without touching the policy's random stream."""
    if seed is not None:
        if slot is not None:
            raise ValueError("Specify either a slot or a seed")
        return Random(seed).choice(SLOTS)
    if slot is None:
        return DEFAULT_SLOT
    if slot not in SLOTS:
        raise ValueError(f"Expected one of {SLOTS}")
    return slot


def tower(slot):
    """Compose the two original block variants without changing any slot pose."""
    slot = loose_slot(slot=slot)
    stage = Usd.Stage.CreateInMemory()
    stage.GetRootLayer().subLayerPaths = [str(MODELS / f"{SCENE}_physics.usdc")]
    if slot != DEFAULT_SLOT:
        a, b = (stage.GetPrimAtPath("/" + name) for name in (DEFAULT_SLOT, slot))
        for key in ("physics:mass", "physics:centerOfMass", "physics:diagonalInertia"):
            x, y = a.GetAttribute(key), b.GetAttribute(key)
            v, w = x.Get(), y.Get()
            x.Set(w)
            y.Set(v)
        a, b = a.GetChild("block_mesh"), b.GetChild("block_mesh")
        x, y = a.GetAttribute("points"), b.GetAttribute("points")
        v, w = x.Get(), y.Get()
        x.Set(w)
        y.Set(v)
        a.GetRelationship("material:binding:physics").SetTargets(["/wood"])
        b.GetRelationship("material:binding:physics").SetTargets(["/loose"])
    return stage


def set_models(stage, edits, selected):
    """Keep the visual and tactile meshes in sync, including on a new episode."""
    with Usd.EditContext(stage, edits):
        for name in SLOTS:
            model = "jenga_block_loose" if name == selected else "jenga_block"
            prim = stage.GetPrimAtPath(f"/World/Objects/{name}/Model")
            prim.GetReferences().SetReferences([Sdf.Reference(str(MODELS / f"{model}.usdc"))])


def create_session(stage, edits, *, slot=None, seed=None):
    """Create a native session with exactly one loose fourth-row block.

    Specify a name from SLOTS or a reproducible seed. The usual UI can still
    load the packaged centre-block episode directly. Run the same three
    actions in order and close the session after use.
    """
    from .physics import Manipulation

    selected = loose_slot(slot=slot, seed=seed)
    set_models(stage, edits, selected)
    if selected == DEFAULT_SLOT:
        return Manipulation(stage, edits, SCENE, Jenga)

    # The native loader attaches a named physics layer before it constructs
    # tensor views. Export only the variant opinions, never edit the package.
    with TemporaryDirectory() as directory:
        path = Path(directory) / SCENE
        physics = tower(selected)
        physics.GetRootLayer().Export(f"{path}_physics.usdc")
        return Manipulation(stage, edits, path, Jenga)


def grasp_pose(sim, origin, frame, offset, orientation, fingers):
    """Align the open left hand to the measured block, including any yaw."""
    q = sim.home.copy()
    q[0] = [*RECEIVE, *fingers, *FOLDED]
    palm = sim.palms(q)[0]
    wrist = frame * Rotation.from_quat(orientation)
    turn = (wrist * Rotation.from_matrix(palm[:3, :3]).inv()).as_rotvec()
    goal = origin + frame.apply(offset)
    return sim.shift(q, [goal - palm[:3, 3], STILL], [turn, STILL])


def check_tower(poses, start, i, force):
    """Check the loose block on end and the other twenty blocks after release."""
    rot = Rotation.from_quat(poses[:, 3:]).as_matrix()
    center = poses[i, :3] + rot[i, :, 2] * HALF_THICKNESS
    drift = np.delete(poses[:, :3] - start, i, axis=0)
    if (
        abs(rot[i, 2, 0]) < np.cos(np.deg2rad(8))
        or np.linalg.norm(center[:2] - TOP[:2]) > 0.024
        or abs(center[2] - TOP[2]) > 0.004
        or np.linalg.norm(drift[:, :2], axis=1).max() > 0.015
        or drift[:, 2].min() < -0.008
        or np.delete(rot[:, 2, 2], i).min() < np.cos(np.deg2rad(6))
        or force > 0.15
    ):
        raise RuntimeError("Tower unstable")


class Jenga:
    robot = "tabletop_revotron"
    actions = ("Probe", "Extract", "Stack")
    target = DEFAULT_SLOT

    def __init__(self, sim):
        from .physics import BODY, STEP

        require(STEP == 1 / 480 and len(reporting_links(sim)) == 66, "Invalid PhysX setup")
        self.sim = sim
        self.previous = sim.home.copy()
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.array([0], np.int32)
        self.blocks = sim.view.create_rigid_body_view("/b_*")
        names = self.blocks.prim_paths
        self.models = [sim.stage.GetPrimAtPath("/World/Objects" + n) for n in names]
        self.start = self.blocks.get_transforms()[:, :3].copy()
        row = ["/" + name for name in SLOTS]
        self.slot = 0
        self.ids = [names.index(name) for name in row]
        tips = [
            f"{BODY}/{n}_DIP_Link"
            for n in ("right_index", "left_thumb", "left_index", "left_middle")
        ]
        self.contact = sim.view.create_rigid_contact_view(tips, [row] * len(tips))

    def before_step(self):
        """Interpolate drive targets at the physics rate without changing gains."""
        sim = self.sim
        part = sim.clock % SUBSTEPS + 1
        self.drive[0, sim.ids] = self.previous + (sim.target - self.previous) * (part / SUBSTEPS)
        sim.hand.set_dof_position_targets(self.drive, self.instances)
        if part == SUBSTEPS:
            self.previous = sim.target.copy()

    def show(self):
        from .physics import show_pose

        for model, pose in zip(self.models, self.blocks.get_transforms()):
            show_pose(model, pose)

    def force(self):
        from .physics import STEP

        return np.linalg.norm(self.contact.get_contact_force_matrix(STEP), axis=-1)

    def pose(self):
        return self.blocks.get_transforms()[self.ids[self.slot]].astype(float)

    def probe(self, sim):
        seed = sim.home.copy()
        index = (0.24552, 0.1998, 0.10544, -0.06009)
        seed[1] = [*PROBE, *THUMB, *index] + [0, 1.2, 1.35, 0.75] * 3

        def right(x, z=0):
            offset = self.start[self.ids[self.slot]] - self.start[self.ids[0]]
            return sim.shift(seed, [STILL, offset + [x, 0, z]])

        yield from sim.move(right(0.06, 0.06), 62, "Approaching tower")
        for i, name in enumerate(SLOTS):
            self.slot, self.target = i, name
            yield from sim.move(right(0.024), 36, "Aligning")
            yield from sim.move(right(0.003), 24, "Approaching block")
            yield from sim.move(right(-0.00105), 20, "Testing resistance")
            yield from sim.move(sim.target, 14, "Testing resistance")
            # A loaded block maintains resistance. The loose one slides and
            # unloads the compliant pad under the same small displacement.
            resistance = self.force()[0, i]
            yield from sim.move(right(0.022), 27, "Withdrawing")
            if resistance < 0.08 and self.pose()[0] < -0.0003:
                break
        else:
            raise RuntimeError("No loose block found")

        # Start 3 mm outside the end face. Stop with about 12 mm exposed
        # to keep the hard shell and the thicker PIP clear of the tower.
        seed[1] = [*PUSH, *THUMB, *POINT, *TUCK]
        # Compensate for the slight change in arm sag across the row.
        height = (0.00024, 0.000175)[self.slot]
        yield from sim.move(right(0.043, 0.040), 62, "Lining up")
        yield from sim.move(right(0.018, height), 36, "Lowering index")
        yield from sim.move(right(0.003, height), 40, "Centering pad")
        yield from sim.move(sim.target, 24, "Steadying")
        # Ramp up and down over 0.2 s around a steady 15.5 mm/s feed.
        ramp = np.sin(np.linspace(0, np.pi / 2, 13)) ** 2
        weights = np.r_[ramp, np.ones(50), ramp[::-1]]
        for step in weights / weights.sum():
            yield from sim.translate([STILL, [-0.01625 * step, 0, 0]], 1, "Pushing")
        # Let the pad unload and compensate for the small downward drift
        # on retraction until the fingertip clears the lower course.
        yield from sim.move(sim.target, 2, "Unloading pad")
        yield from sim.translate([STILL, [0.005, 0, 0.00055]], 50, "Unloading pad")
        yield from sim.translate([STILL, [0.01725, 0, 0]], 65, "Withdrawing")
        require(-0.0145 < self.pose()[0] < -0.0115, "Block outside edge pinch reach")
        yield from sim.move(right(0.055, 0.048), 38, "Clearing tower")

    def extract(self, sim):
        p = self.pose()
        q = grasp_pose(sim, p[:3], Rotation.from_quat(p[3:]), EDGE, EDGE_ROT, EDGE_OPEN)
        yield from sim.move(sim.shift(q, [[-0.048, 0, 0.034], STILL]), 85, "Approaching")
        yield from sim.move(sim.shift(q, [[-0.031, 0, 0], STILL]), 32, "Lowering")
        yield from sim.translate([[0.025, 0, 0], STILL], 34, "Approaching edge")
        yield from sim.translate([[0.006, 0, 0], STILL], 26, "Finding edge")
        q = sim.target.copy()
        q[0, 7:20] = EDGE_GRIP
        yield from sim.move(q, 36, "Pinching edge")
        yield from sim.move(q, 13, "Probing edge")
        require(self.force()[1:, self.slot].min() > 0.08, "Edge pinch failed")
        yield from sim.translate([[-0.0404, 0, 0], STILL], 52, "Drawing out")
        yield from sim.move(sim.target, 14, "Checking support")
        require(
            -0.054 < self.pose()[0] < -0.047 and self.force()[1:, self.slot].min() > 0.08,
            "Block slipped during draw",
        )
        q = sim.target.copy()
        q[0, 7:20] = EDGE_OPEN
        yield from sim.move(q, 32, "Opening edge pinch")
        yield from sim.translate([[-0.044, 0, 0], STILL], 32, "Clearing edge")

        # The far end still rests on the tower while the pads move inward.
        p = self.pose()
        q = grasp_pose(sim, p[:3], Rotation.from_quat(p[3:]), GRASP, WRIST, OPEN)
        yield from sim.move(sim.shift(q, [[-0.058, 0, 0.024], STILL]), 60, "Repositioning")
        yield from sim.move(sim.shift(q, [[-0.050, 0, 0], STILL]), 38, "Lowering")
        yield from sim.translate([[0.050, 0, 0], STILL], 40, "Aligning pinch")
        q = sim.target.copy()
        q[0, 7:20] = GRIP
        yield from sim.move(q, 37, "Pinching")
        yield from sim.move(q, 12, "Checking grip")
        if self.force()[1:, self.slot].min() < 0.08:
            raise RuntimeError("Pinch failed")
        # Test the slide under load before committing to a long pull. A short
        # inward push keeps the far end supported while all three pads engage.
        start = self.pose()[0]
        yield from sim.translate([[0.0012, 0, 0], STILL], 18, "Pushing to check grip")
        yield from sim.move(sim.target, 6, "Checking slide")
        require(
            0.0005 < self.pose()[0] - start < 0.003 and self.force()[1:, self.slot].min() > 0.08,
            "Block did not slide with the grip",
        )
        yield from sim.translate([[-0.150 - self.pose()[0], 0, 0], STILL], 85, "Pulling")
        p = self.pose()
        # Once the tail clears the tower it swings down under gravity. Stand
        # the block on the table while the thumb and middle finger guide it.
        require(p[0] < -0.11 and self.force()[[1, 3], self.slot].min() > 0.08, "Incomplete pull")
        pivot = p[:3] + Rotation.from_quat(p[3:]).apply([-0.033, 0, HALF_THICKNESS])
        palm = sim.palms(sim.target)[0, :3, 3]
        turn = Rotation.from_euler("y", 43, degrees=True)
        goal = pivot + [-0.039, 0, 0.023] + turn.apply(palm - pivot)
        q = sim.shift(sim.target, [goal - palm, STILL], [turn.as_rotvec(), STILL])
        q[0, 13] -= 0.016  # Ease off the index MCP to clear the corner.
        yield from sim.move(q, 48, "Raising the free end")
        yield from sim.move(q, 27, "Balancing")
        q = sim.target.copy()
        q[0, 7:20] = OPEN
        q[0, [21, 25]] = 1.535  # Tuck the ring and little fingers past the upright edge.
        yield from sim.move(q, 36, "Opening the pinch")
        yield from sim.translate([[-0.065, 0, 0.012], STILL], 42, "Clearing the block")
        yield from sim.move(sim.target, 15, "Checking balance")
        p = self.pose()
        if p[0] > -0.110 or Rotation.from_quat(p[3:]).as_matrix()[2, 0] > -0.99:
            raise RuntimeError("Block not standing clear")

    def stack(self, sim):
        p = self.pose()
        frame = Rotation.from_quat(p[3:]) * Rotation.from_euler("y", -90, degrees=True)
        center = p[:3] + frame.apply([HALF_THICKNESS, 0, 0])
        q = grasp_pose(sim, center, frame, TOP_POS, TOP_ROT, SPREAD)
        back = frame.apply([-0.047, 0, 0])
        yield from sim.move(sim.shift(q, [back, STILL]), 58, "Repositioning")
        yield from sim.translate([-back, STILL], 42, "Centering the grip")
        q = sim.target.copy()
        q[0, 7:20] = PINCH
        yield from sim.move(q, 36, "Gripping upright")
        yield from sim.move(q, 15, "Testing grip")
        if self.force()[1:, self.slot].min() < 0.08:
            raise RuntimeError("Upright grip failed")
        yield from sim.translate([[0, 0, 0.216], STILL], 95, "Lifting")
        # Correct any slip and tilt using the measured pose as we descend.
        for gap, ticks in ((0.066, 115), (0.018, 56), (0.003, 36), (0.0002, 32)):
            if self.force()[1:, self.slot].min() < 0.08:
                raise RuntimeError("Grip slipped")
            p = self.pose()
            block = Rotation.from_quat(p[3:])
            axis = block.as_matrix()[:, 0]
            turn = Rotation.from_rotvec(np.cross(axis, [0, 0, -1]))
            center = p[:3] + block.apply([0, 0, HALF_THICKNESS])
            palm = sim.palms(sim.target)[0, :3, 3]
            goal = (TOP + [0, 0, gap]) + turn.apply(palm - center)
            q = sim.shift(sim.target, [goal - palm, STILL], [turn.as_rotvec(), STILL])
            yield from sim.move(q, ticks, "Carrying" if gap > 0.05 else "Placing on end")
        q = sim.target.copy()
        q[0, 7:20] = SPREAD
        yield from sim.move(q, 40, "Releasing")
        yield from sim.translate([[-0.11, -0.018, 0.025], STILL], 60, "Withdrawing")
        yield from sim.move(sim.home, 140, "Returning home")
        for _ in range(121):
            yield sim.step(sim.home, "Checking tower")
            check_tower(
                self.blocks.get_transforms(), self.start, self.ids[self.slot], self.force().sum()
            )

    def run(self, sim, index):
        yield from (self.probe, self.extract, self.stack)[index](sim)
