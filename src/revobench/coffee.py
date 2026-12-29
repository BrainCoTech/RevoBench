"""Unlock, remove and re-seat a free three-lug espresso portafilter."""

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from .motion import joint_spline
from .tabletop.safety import reporting_links, require, verify_motion

FILTER = "E_portafilter_4"
DIGITS = ("thumb", "index", "middle", "ring", "little")
SUBSTEPS = 8
RATE = 480
STAGES = (
    "Approaching",
    "Grasping",
    "Unlocking",
    "Lowering",
    "Aligning",
    "Inserting",
    "Locking",
    "Releasing",
    "Withdrawing",
    "Checking lock",
)


def verify_bayonet(stages, poses, grip, touching, bearing):
    """Check the measured filter pose, digit loads and head contact at 480 Hz."""
    n = len(stages)
    poses = np.asarray(poses)
    grip = np.asarray(grip)
    touching = np.asarray(touching)
    bearing = np.asarray(bearing)
    require(n and poses.shape == (n, 7) and np.isfinite(poses).all(), "Invalid filter trace")
    require(np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-5), "Invalid rotation")
    require(grip.shape == (n, 5) and np.isfinite(grip).all() and (grip >= 0).all(), "Invalid grasp")
    require(touching.shape == bearing.shape == (n,) and np.isfinite(bearing).all(), "Invalid loads")
    stages = np.asarray(stages)
    starts = np.r_[0, np.flatnonzero(stages[1:] != stages[:-1]) + 1]
    require(tuple(stages[starts]) == STAGES, "Missing or out-of-order operation")
    _, grasp, turn, lower, hold, lift, lock, release, withdraw, check = starts
    require(n - check >= RATE * 1.5, "Hanging check too short")
    require(lift - hold >= RATE // 4, "No detached hold")

    xyz = 1000 * (poses[:, :3] - poses[grasp - 1, :3])
    height = xyz[:, 2]
    attitude = Rotation.from_quat(poses[:, 3:]).as_matrix()
    yaw = np.degrees(np.arctan2(attitude[:, 1, 0], attitude[:, 0, 0]))
    radius = np.linalg.norm(xyz[:, :2], axis=1)
    require(abs(yaw[turn - 1]) < 3 and abs(height[turn - 1]) < 2, "Filter not initially locked")
    require(
        np.max(radius) < 6 and np.min(attitude[:, 2, 2]) > np.cos(np.radians(10)),
        "Filter tilted or slipped",
    )
    require(abs(yaw[lower - 1] - 50) <= 3 and abs(height[lower - 1]) < 3, "Incomplete unlock")
    require(np.max(abs(yaw[lower:lock] - 50)) <= 4, "Lost bayonet alignment")
    drop = -height[hold:lift]
    require(
        drop.min() >= 50 and drop.max() <= 70 and not bearing[hold:lift].any(),
        "Filter still attached",
    )
    require(abs(height[lock - 1]) < 2.5 and radius[lock - 1] < 3, "Filter missed entry slots")
    require(abs(yaw[release - 1]) < 4 and abs(height[release - 1]) < 2.5, "Filter failed to relock")
    held = grip[turn:release]
    require((np.count_nonzero(held > 0.1, axis=1) >= 2).mean() > 0.95, "Lost handle contact")
    require(not touching[withdraw:].any(), "Robot still supporting filter")
    drift = np.linalg.norm(xyz[withdraw:] - xyz[withdraw], axis=1).max()
    require(
        drift < 1 and np.max(abs(height[withdraw:])) < 2 and np.max(abs(yaw[withdraw:])) < 4,
        "Unstable lock after release",
    )
    require(bearing[check:].mean() > 3, "Head is not bearing the filter weight")
    return {
        "unlock_deg": float(yaw[lower - 1]),
        "drop_mm": float(np.median(drop)),
        "reinsert_deg": float(yaw[lock - 1]),
        "relock_deg": float(yaw[release - 1]),
        "hanging_deg": float(yaw[-1]),
        "hanging_drift_mm": float(drift),
        "hanging_s": (n - check) / RATE,
        "support_N": float(bearing[check:].mean()),
    }


# Fixed-start IK solutions in joint_names order (radians).
# fmt: off
LEFT_REACH = np.array([
    [2.1, -0.86, -1.09, -2.31, -1.43, -0.76, -0.28],
    [1.18, -0.9771260315, -0.0276881623, -1.8617133199, -2.3632659536, -0.9212757764, -0.4528758155],
    [0.82, -1.069960059, 0.1242698888, -1.8679846876, -2.6659794625, -1.0203663389, -0.4456012708],
    [0.8263576783, -1.08988332, -0.001028659, -1.7414467947, -2.6148669295, -0.8694712474, -0.353015046],
    [0.7063576783, -1.0588658087, 0.0439071552, -1.8555450203, -2.6841845727, -0.9461658866, -0.3078255036],
])
RIGHT_REACH = np.array([
    [1.765, -1.065, -1.3, -2.524, 1.17, 0.55, -0.74],
    [1.193, -1.24, -0.622, -2.432, 2.18, 0.735, -1.5],
    [1.28, -1.51, -0.51, -2.219, 2.65, 0.83, -1.561],
    [1.3735377453, -1.7944907943, -0.6199841465, -1.8597775639, 2.9330847429, 0.9641915334, -1.5506137603],
    [1.3665377453, -1.8534907943, -0.6579841465, -1.7767775639, 2.9530847429, 1.0391915334, -1.5626137603],
])
RIGHT_HAND = np.array([1.2255047601, 1.4190447269, 0.9696424883, 0.1290776813, 0.5741074189, 0.3372940551, 0.2789851929, 0.5915554891, 1.1558329465, -0.0164233937, 0.1770864926, 1.5259598398, 0.3360544922, 0.0543673504, 0.5794222902, 1.5909576166, 0.6161991583, 0.1103867082, 1.0401621983, 1.5772331978, 0.6450217996])
UNLOCK = np.array([
    [1.3665377453, -1.8534907943, -0.6579841465, -1.7767775639, 2.9530847429, 1.0391915334, -1.5626137603],
    [1.3505170106, -1.7835895305, -0.6403478001, -1.8407520976, 2.8747318285, 1.0214875679, -1.5570135606],
    [1.3307599294, -1.7120446058, -0.6250408564, -1.9012266951, 2.7961063077, 1.0101267139, -1.5538575071],
    [1.3102573199, -1.6405480369, -0.6132768842, -1.9581676804, 2.713524826, 1.0043844142, -1.5459722309],
    [1.292, -1.5707264697, -0.6065519019, -2.0114799181, 2.6235171628, 1.0024866403, -1.5267969292],
    [1.2780954285, -1.5036031454, -0.6060838034, -2.0610129666, 2.5235113265, 1.0020559172, -1.492107644],
    [1.2671218492, -1.4378863905, -0.6108517006, -2.1065669406, 2.4136366751, 1.0023530796, -1.4442481944],
    [1.2579166307, -1.3726046724, -0.619938979, -2.147899237, 2.2938720982, 1.0027210189, -1.3847536954],
    [1.252, -1.3087895065, -0.6343663151, -2.1847332042, 2.1634726872, 1.0002130096, -1.3117257736],
    [1.2509027538, -1.24770334, -0.6553252647, -2.2167696458, 2.0237883241, 0.9911922178, -1.2256072679],
    [1.254659177, -1.1898150557, -0.6829375703, -2.2437016624, 1.8788282451, 0.9732419602, -1.1308647775],
    [1.2629292141, -1.135575106, -0.7169842015, -2.26523274, 1.7339134845, 0.9447596372, -1.0334051275],
    [1.2750075093, -1.0853819905, -0.7568492332, -2.2810971516, 1.5943322815, 0.9052209317, -0.9391196798],
    [1.2890739456, -1.038835192, -0.800760888, -2.2910807704, 1.4634615211, 0.8560466215, -0.8523844638],
    [1.3030965144, -0.995234429, -0.8464752521, -2.2950396034, 1.3424248961, 0.799395349, -0.7750091055],
    [1.3150805232, -0.9536639515, -0.891496302, -2.2929131257, 1.2307308939, 0.7375746225, -0.7067804039],
    [1.3241047813, -0.9140400595, -0.9342168745, -2.284730022, 1.1281027704, 0.6716675261, -0.646910029],
    [1.3304568325, -0.8775651895, -0.9743748496, -2.2706052452, 1.0354227293, 0.6013804055, -0.5952742455],
    [1.3344887023, -0.8457027021, -1.0120700707, -2.2507289557, 0.9536393278, 0.5264169768, -0.5521048429],
    [1.3365524163, -0.8200707702, -1.0477553352, -2.2253493659, 0.8835192593, 0.4465779388, -0.517832163],
    [1.337, -0.8024060656, -1.0822675315, -2.1947523325, 0.8255451636, 0.3617266492, -0.493007011],
])
VERTICAL = np.array([
    [0.7063576783, -1.0588658087, 0.0439071552, -1.8555450203, -2.6841845727, -0.9461658866, -0.3078255036, 1.337, -0.8024060656, -1.0822675315, -2.1947523325, 0.8255451636, 0.3617266492, -0.493007011],
    [0.7239346314, -1.0606398347, 0.039556925, -1.8423444939, -2.6748382188, -0.936463763, -0.3158392551, 1.3525273438, -0.8083809772, -1.0808169231, -2.1875748261, 0.836311402, 0.3549303778, -0.4790247035],
    [0.7912576783, -1.0694533486, 0.0195081385, -1.7884253143, -2.6389720873, -0.8971736252, -0.3461414975, 1.412, -0.8383357807, -1.0802682276, -2.1560075024, 0.8816067171, 0.3238723363, -0.4290962935],
    [0.8585807251, -1.0818155216, -0.006168229, -1.7291301932, -2.6023980535, -0.8544111152, -0.3757315452, 1.4714726563, -0.8800033538, -1.0885762882, -2.1181896364, 0.9335056298, 0.2839069151, -0.3844904114],
    [0.8761576783, -1.0856897068, -0.0138486226, -1.7127487045, -2.5926219767, -0.8426509734, -0.383330748, 1.487, -0.8929532248, -1.0923816697, -2.1073216999, 0.9482342814, 0.2718008545, -0.3736514398],
    [0.8579596314, -1.0789740298, -0.0042072742, -1.7329718623, -2.6038108732, -0.8561629395, -0.3772202871, 1.4714726563, -0.8770973232, -1.0853232226, -2.1212207561, 0.9326842075, 0.2882148371, -0.3833416735],
    [0.7882576783, -1.0560744507, 0.0283449116, -1.8068686403, -2.6450697178, -0.9052587299, -0.3531757994, 1.412, -0.8263037006, -1.0662689286, -2.1708582295, 0.8792231452, 0.3431788279, -0.4247216214],
    [0.7185557251, -1.0371562161, 0.0543248991, -1.875325665, -2.6846503129, -0.9504068846, -0.3279884087, 1.3525273438, -0.7896325814, -1.0583932512, -2.2145547472, 0.8341659002, 0.3876052804, -0.4733009261],
    [0.7003576783, -1.032800351, 0.0600691613, -1.8923257257, -2.6948309513, -0.9615769166, -0.3212093584, 1.337, -0.7822210115, -1.0579904402, -2.2249422143, 0.823676774, 0.3977054999, -0.487251037],
])
RELOCK = np.array([
    [1.33700000000, -0.78222101150, -1.05799044020, -2.22494221430, 0.82367677400, 0.39770549990, -0.48725103700],
    [1.33700731010, -0.78296130480, -1.05738664820, -2.22586420340, 0.82548471890, 0.40013359850, -0.48837452180],
    [1.33702193130, -0.78717573450, -1.05324133750, -2.23108484480, 0.83626005900, 0.41462831590, -0.49450862490],
    [1.33687058760, -0.79661650870, -1.04256715830, -2.24183355250, 0.86114086620, 0.44679295870, -0.50752888810],
    [1.33608021650, -0.81254106740, -1.02365805770, -2.25685495050, 0.90309347760, 0.49630423040, -0.52862296830],
    [1.33391945860, -0.83624892109, -0.99675149462, -2.27375953273, 0.96397585005, 0.55859212985, -0.56013556859],
    [1.32960252120, -0.86584428633, -0.96184293256, -2.29001563780, 1.04213326886, 0.62856444441, -0.60169687886],
    [1.32251225150, -0.89708711292, -0.91847192733, -2.30357625761, 1.13302353347, 0.70289632679, -0.65034513320],
    [1.31216144520, -0.93188322502, -0.86883379000, -2.31237329763, 1.23828979412, 0.77724156779, -0.70974124953],
    [1.29790305010, -0.97527791390, -0.81497097329, -2.31420382138, 1.36584159954, 0.84843480931, -0.78827887992],
    [1.28065235060, -1.03177388291, -0.75897509673, -2.30655450978, 1.52582357197, 0.91324096000, -0.89448838980],
    [1.26417175250, -1.09924876323, -0.70502001242, -2.28807164111, 1.71490720507, 0.96603428309, -1.02469308041],
    [1.25339321870, -1.17593725126, -0.65883438777, -2.25843955182, 1.92137090910, 1.00082720251, -1.16657299768],
    [1.25094157260, -1.25953635924, -0.62407289727, -2.21830209028, 2.12623481646, 1.01673848277, -1.30107283279],
    [1.25741152170, -1.34683526887, -0.60190598487, -2.16947654260, 2.31138795669, 1.01856559974, -1.41054994527],
    [1.26948684690, -1.43303087038, -0.58999352232, -2.11462977192, 2.46904075490, 1.01508580066, -1.49069580911],
    [1.28385493930, -1.51429722710, -0.58577926313, -2.05689147908, 2.59997785217, 1.01243602129, -1.54624850940],
    [1.30797021828, -1.59138214007, -0.59374697570, -2.00248864918, 2.69431716034, 1.00804719667, -1.56258691009],
    [1.33004174620, -1.65425488969, -0.60464401116, -1.95654100589, 2.76078422672, 1.00747186632, -1.56285195419],
    [1.34482558020, -1.70188155118, -0.61417799037, -1.91912025511, 2.80941944472, 1.01025090292, -1.56197059823],
    [1.35370225935, -1.73699504044, -0.62203411794, -1.88967605528, 2.84454142004, 1.01409177642, -1.56174150639],
    [1.35888757788, -1.76234186937, -0.62835286330, -1.86743421938, 2.86908838479, 1.01768255810, -1.56154866703],
    [1.36177434129, -1.77988486425, -0.63308726775, -1.85148931615, 2.88567831572, 1.02058837636, -1.56146433930],
    [1.36328985322, -1.79122519835, -0.63632114137, -1.84090756467, 2.89624237664, 1.02266560383, -1.56147032836],
    [1.36401224233, -1.79755919525, -0.63819379891, -1.83489698050, 2.90208329075, 1.02389885435, -1.56149037565],
    [1.36422565556, -1.79959580150, -0.63880688461, -1.83294861752, 2.90395148473, 1.02430702167, -1.56149826905],
])
SUPPORT_LIFT = np.array([0, 0.0015312169, -0.0046844548, -0.0052697018, 0.0067029098, -0.001424234, 0.0098856984])
# fmt: on


def _hold(q, ticks):
    return np.repeat(q[None], ticks, axis=0)


def _ease(ticks):
    t = np.arange(1, ticks + 1) / ticks
    return t**3 * (10 - 15 * t + 6 * t**2)


def trajectory(home):
    """60 Hz joint commands. The cup hangs freely throughout the final dwell."""
    support = np.array(
        [
            0.65,
            0.5,
            0.45,
            0.25,
            0.25,
            -0.035,
            0.08,
            0.001,
            0.001,
            0.035,
            0.08,
            0.001,
            0.001,
            *([0, 0.08, 0.001, 0.001] * 2),
        ]
    )
    open_hand = RIGHT_HAND.copy()
    open_hand[[0, 5, 10, 14, 18]] += [-0.25, 0.125, -0.109, -0.119, -0.10]
    grasp = np.r_[RIGHT_REACH[-1], RIGHT_HAND]
    closed = grasp.copy()
    closed[[7, 12, 17, 21, 25, 26]] += [0.14, -0.029, 0.10, 0.088, 0.012, -0.09]

    # Approach under the two spouts first. The other wrist clears the fascia.
    left = joint_spline(
        home[0],
        *(
            (n, np.r_[arm, support])
            for n, arm in zip((90, 84, 42, 32), LEFT_REACH[:4], strict=True)
        ),
    )
    right = joint_spline(
        home[1],
        *(
            (n, np.r_[arm, open_hand])
            for n, arm in zip((85, 48, 30, 25, 31), RIGHT_REACH, strict=True)
        ),
    )
    approach = np.stack(
        (np.vstack((left, _hold(left[-1], 71))), np.vstack((_hold(home[1], 100), right))), axis=1
    )
    yield approach
    close = joint_spline(right[-1], (30, grasp), (24, closed))
    yield np.stack((_hold(left[-1], 69), np.vstack((close, _hold(closed, 15)))), axis=1)

    # Allow the right wrist to lead the handle as the compliant pads load up.
    handoff = _hold(np.stack((left[-1], closed)), 184)
    handoff[:174, 1, :7] = CubicSpline(np.linspace(0, 1, len(UNLOCK)), UNLOCK)(_ease(174))
    handoff[174:, 1] = handoff[173, 1]
    handoff[52:120, 0, :7] = joint_spline(left[-1, :7], (68, LEFT_REACH[-1]))
    handoff[120:, 0, :7] = LEFT_REACH[-1]
    flex = np.r_[_ease(65), np.ones(43)][:, None]
    handoff[76:, 0, 13:16] += flex * [0.042, 0.061, 0.045]
    handoff[76:, 0, 17:20] += flex * [0.062, 0.077, 0.08]
    yield handoff

    # Each set of five arm poses follows the vertical stroke. The two hands
    # compensate for load transfer as the lugs clear the bottom of the slots.
    u = _ease(56)
    distances = np.r_[0, u[13::14]]
    down = _hold(handoff[-1], 56)
    down[:, :, :7] = CubicSpline(distances, VERTICAL[:5])(u).reshape(56, 2, 7)
    load = np.r_[np.zeros(2), _ease(36), np.ones(18)]
    down[:, 0, 17] += load * 0.026
    down[:, 1, 7] -= load * 0.045
    down[:, 1, 10] += load * 0.05
    yield down
    yield _hold(down[-1], 18)
    up = _hold(down[-1], 66)
    up[:56, :, :7] = CubicSpline(distances, VERTICAL[4:])(u).reshape(56, 2, 7)
    up[56:] = up[55]
    yield up

    # Keep both outlets supported until the lugs pass the entry lips.
    lock = _hold(up[-1], 175)
    lock[:, 1, :7] = CubicSpline(np.arange(0, 176, 7), RELOCK, bc_type="clamped")(np.arange(1, 176))
    settle = np.r_[_ease(30), np.ones(145)]
    lock[:, 1, 10] -= settle * 0.005
    lock[34:121, 0] = joint_spline(up[-1, 0], (87, left[-1]))
    lock[121:, 0] = left[-1]
    lift = settle * np.r_[np.ones(34), 1 - _ease(27), np.zeros(114)]
    lock[:, 0, :7] += lift[:, None] * SUPPORT_LIFT
    lock[:, 0, 12] += lift * 0.012
    lock[:, 0, 16] -= lift * 0.012
    yield np.vstack((lock, _hold(lock[-1], 10)))

    # The seated handle can rest at either side of the bayonet play. Open
    # the little finger wider and tuck the index while crossing its tail.
    opened = lock[-1].copy()
    opened[1, 7:] = open_hand
    opened[1, 25] -= 0.12
    clear = approach[-1].copy()
    clear[1, 25] = opened[1, 25]
    yield np.vstack(
        (joint_spline(lock[-1], (46, opened)), joint_spline(opened, (34, clear)))
    )
    retreat = np.concatenate((approach[-2::-1], home[None]))
    retreat[:43, 1, 25] -= 0.12 * (1 - _ease(43))
    retreat[76:126, 1, 12] -= 0.11 * np.r_[_ease(25), 1 - _ease(25)]
    yield retreat
    yield _hold(home, 90)


@lru_cache(maxsize=256)
def _shape(actor, collider):
    from pxr import PhysicsSchemaTools

    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return (
        str(PhysicsSchemaTools.intToSdfPath(actor)).rsplit("/", 1)[-1],
        "_DIP_rubber_link/" in path,
        path.rsplit("/", 1)[-1],
    )


class Coffee:
    robot = "tabletop_revotron"
    actions = ("Unlock & Relock",)
    target = "handle"

    def __init__(self, sim):
        self.sim = sim
        self.body = sim.view.create_rigid_body_view("/root/" + FILTER)
        self.visual = sim.stage.GetPrimAtPath("/World/Objects/coffee/Model/" + FILTER)
        self.links = reporting_links(sim)
        require(len(self.links) == 66 and self.body.count == 1, "Incomplete coffee scene")
        self.elbows = [sim.meta.link_names.index("Link4_" + side) for side in ("L", "R")]
        self.pair_depth = {}
        self.max_elbow = 0
        self.samples = []
        self.result = None

    def show(self):
        from .physics import show_pose

        show_pose(self.visual, self.body.get_transforms()[0])

    def before_step(self):
        # Interpolate only the named robot targets. The filter is a free body.
        if self.part:
            self.sample()
        self.part += 1
        q = self.start + (self.sim.target - self.start) * (self.part / SUBSTEPS)
        command = np.empty((1, 56), dtype=np.float32)
        command[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(command, np.zeros(1, dtype=np.int32))

    def sample(self):
        links = self.sim.hand.get_link_transforms()[0]
        elbow = float(links[self.elbows, 2].max())
        require(np.isfinite(elbow), "Missing elbow pose")
        self.max_elbow = max(self.max_elbow, elbow)
        grip = np.zeros(5)
        touching = False
        bearing = 0.0
        headers, data = self.sim.sim.get_contact_report()
        for header in headers:
            if not header.num_contact_data:
                continue
            a, pa, ca = _shape(header.actor0, header.collider0)
            b, pb, cb = _shape(header.actor1, header.collider1)
            if b in self.links or a == FILTER:
                a, b, ca, cb = b, a, cb, ca
            pair = a, b, "soft" if pa or pb else "rigid"
            start = header.contact_data_offset
            for j in range(start, start + header.num_contact_data):
                c = data[j]
                depth = -1000 * c.separation
                load = abs(sum(c.normal[k] * c.impulse[k] for k in range(3))) * RATE
                if depth <= 0 and load < 1e-6:
                    continue
                self.pair_depth[pair] = max(self.pair_depth.get(pair, 0), depth)
                if b == FILTER:
                    if a in self.links:
                        touching = True
                        if a.startswith("right_") and cb.startswith("Grip_"):
                            finger = a.split("_")[1]
                            if finger in DIGITS:
                                grip[DIGITS.index(finger)] += load
                    else:
                        bearing += load
        self.samples.append(
            (self.stage, self.body.get_transforms()[0].copy(), grip, touching, bearing)
        )

    def run(self, sim, index):
        require(sim is self.sim and index == 0 and not self.samples, "Reset the scene first")
        for label, path in zip(STAGES, trajectory(sim.home), strict=True):
            self.stage = label
            for q in path:
                self.start, self.part = sim.target, 0
                status = sim.step(q, label)
                self.sample()
                yield status
        self.result = verify_motion(
            self.max_elbow, self.pair_depth, self.links, worktops=("Table", "desk")
        )
        self.result.update(verify_bayonet(*zip(*self.samples)))
        self.result["substeps"] = len(self.samples)
