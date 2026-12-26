"""Open-loop 60 Hz joint commands for a rim pinch and two loaded wiping strokes.

Joint waypoints are in radians. Cartesian frames are palm targets in millimetres
relative to the desktop. The right arm follows the tilted working planes with
damped IK. Neither body is a motion target.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from ..motion import forward, joint_spline, reach
from .safety import require
from .verify_faces import DESK

# Arm and finger waypoints are calibrated to the scanned rim and sponge.
# fmt: off
SHIFT_BACK = [-0.036, 0.032, -0.006, 0.0]
RIM_APPROACH = (
    (96, [2.681, -1.1453, -2.5696, -2.3177, -1.0475, 0.7144, 0.8852]),
    (74, [
        2.945289356935241, -1.2033002388131373, -2.5002243922996876, -2.160522606424074,
        -1.964940440655916, 0.8662519796687203, 1.1157643158220076,
    ]),
)
LIFT = (
    (49, [
        2.955362187350851, -0.8449503161868707, -2.6739811242399356, -2.2608726700809068,
        -2.353867657782474, 0.9166596848921207, 1.4574859392250654,
    ]),
    (37, [
        2.817876255508302, -0.8105210047938375, -2.6636855341092094, -2.193692843937831,
        -2.3885770432695947, 0.9596952767516338, 1.2888809085015376,
    ]),
    (42, [
        2.6598031718505326, -0.6499732230791619, -2.5305350766648593, -2.221721369254641,
        -2.118948461664238, 1.0102734672049263, 1.0724669587475832,
    ]),
    (45, [
        2.6072873822329616, -0.42465407549378265, -2.4348127506039727, -2.2812856591166146,
        -2.104478417451851, 0.9173373228699253, 1.0698833702821082,
    ]),
    (51, [
        2.233284807323365, -0.1115936864913883, -1.9730927525561515, -2.320395137426059,
        -2.2822901638806066, 0.5325463508269656, 1.2198354109820462,
    ]),
)
TURN = (
    (38, [
        1.922411283054834, -0.08818610012428825, -1.8583208496087191, -2.2801572721567256,
        -2.244387017879018, 0.858731972960425, 1.2362842963536993,
    ]),
    (31, [
        1.7752124299809735, -0.08790916650991808, -1.7639871463727979, -2.338265590389456,
        -1.691123990286359, 1.0471998453140157, 0.8817828711812722,
    ]),
    (32, [
        1.6460271783107008, -0.08059257310425637, -1.558100285674548, -2.4682989671924123,
        -0.85490689573046, 1.025467891059206, 0.4456747834017006,
    ]),
    (34, [
        1.6319951892662024, -0.05648360498057903, -1.1661573388569113, -2.530699729919433,
        -0.1001608056765186, 0.8226561577722555, 0.48948576059962223,
    ]),
    (35, [
        1.6244836976112225, -0.032930745140987386, -0.6657644038843905, -2.331665045384542,
        0.3854242519913474, 0.4772949085127449, 1.1027782796879886,
    ]),
    (35, [
        1.371777471134602, -0.03765510557210289, -0.44511142774738816, -2.084605026867522,
        0.6307134891617527, 0.08438374089055264, 1.2619954605647756,
    ]),
    (34, [
        1.1988837757117594, -0.2827746172316852, -0.22123880588957953, -1.7602517538024292,
        0.8560862698793769, 0.0007412153200096927, 1.570799946784973,
    ]),
)
RIM_OPEN = [
    1.919984845646578, 1.4218843142130286, 1.0399005503143854, -0.2617999613285064, -0.1599999815225601,
    -0.07690804799058217, 0.31578182882017747, 0.7598521877581019, 0.9315255839223306,
    -0.04796085071259558, 0.757728199753611, 0.32533562288628814, 0.8778068633692269,
    -0.33436390209080835, 0.843210167276939, 0.14133128193134958, 0.9448070983334772,
    -0.3048129240978534, 0.5743643291399669, 0.42540344378940226, 0.9978192935437692,
]
RIM_HELD = [
    1.919984845646578, 1.4178843142130286, 1.3291999101638794, -0.04179996132850641, -0.04999998152256009,
    -0.07690804799058217, 0.6297818288201774, 0.904852187758102, 0.9715255839223307,
    -0.04796085071259558, 1.058728199753611, 0.4853356228862881, 0.9178068633692269,
    -0.33436390209080835, 1.144210167276939, 0.30133128193134956, 0.9848070983334772,
    -0.3048129240978534, 0.8883643291399669, 0.5704034437894022, 1.0378192935437691,
]
RIM_PALM = [
    [0.4907192964001097, 0.8331001015449023, -0.2552230258939314, -522.5334316691815],
    [0.8244993927662392, -0.5387091691091642, -0.17318539905493363, 30.91772081642071],
    [-0.2817717577556062, -0.12544581269849936, -0.9512455122668011, 171.12788674287265],
    [0.0, 0.0, 0.0, 1.0],
]
SPONGE_OPEN = [
    1.7982494714807253, 1.4277000427246092, -0.0844999924302101, 1.115404749183699, -0.15999998152254383,
    -0.05711845379217631, 0.5478239019647068, 0.2385483706954268, 0.9036188736099942,
    -0.057687466048016584, 0.4093671153979379, 0.873143266621298, 0.4515133466877834,
    -0.04453775357190012, 0.3913836670253378, 0.8096220061323404, 0.5275099573244494,
    -0.028524712023792535, 0.4604667737769317, 0.27265816515282987, 0.943521596707248,
]
SPONGE_HELD = [
    1.7982494714807253, 1.4277000427246092, 0.012500007569789903, 1.2814047491836988, -0.15999998152254383,
    -0.05711845379217631, 0.7478239019647067, 0.2615483706954268, 0.9036188736099942,
    -0.057687466048016584, 0.5953671153979379, 0.8961432666212981, 0.4515133466877834,
    -0.04453775357190012, 0.5773836670253378, 0.8326220061323404, 0.5275099573244494,
    -0.028524712023792535, 0.6604667737769316, 0.2956581651528299, 0.943521596707248,
]
SPONGE_PALM = [
    [-0.05427237884645132, -0.9973486154763582, -0.04847935748067059, 251.12150677967597],
    [-0.3295504793163011, -0.0279397458985678, 0.9437244577637688, 322.7875978898092],
    [-0.9425767822712076, 0.06719456679311842, -0.32716035780140246, 136.21635055173385],
    [0.0, 0.0, 0.0, 1.0],
]
SPONGE_APPROACH = [
    1.7556095201858932, -0.788558113957423, -1.17239619249931, -2.2214699468538903,
    0.9402469546347058, 0.6766864976221054, -0.37647737536917064,
]
PARK = [
    1.4534164852490752, -1.2206511257134933, -0.7423560053134315, -2.2314437562126597,
    1.7001206058817848, 0.8775999832245751, -0.9850673515400821,
]
INSIDE_READY = [
    1.4023807269347888, -1.509901313961326, -0.441980995507146, -1.8093336834705007,
    1.2991662104693407, 0.3912123966302288, 0.038655019423199904,
]
INSIDE_FRAME = [
    [0.7583236349128611, -0.6273875235392667, 0.1770032769182863, -240.04080891609192],
    [0.6515062069506156, 0.7202447816216925, -0.23830047597842144, 383.91587138175964],
    [0.02202105895199526, 0.29602761670828365, 0.9549255065755895, 123.23229551315306],
    [0.0, 0.0, 0.0, 1.0],
]
INSIDE_STROKE = (59, 2, 10.7, -1.8, 1.8, -0.3)
OUTSIDE_READY = [
    1.4557902834675547, -1.7032362346653438, -1.0634655158377495, -1.947488271591601,
    0.6270517255624869, 0.7468625246425035, -0.5605894534006746,
]
OUTSIDE_FRAME = [
    [0.6257451251301518, -0.49671940509296564, 0.6014256986361171, -174.10773038864136],
    [0.05328790721794956, 0.7964518443344474, 0.6023494489086787, 382.6921582221985],
    [-0.7782052668288634, -0.34486851445202704, 0.5248449965651478, 154.80201482772827],
    [0.0, 0.0, 0.0, 1.0],
]
OUTSIDE_STROKE = (59, 0, 6.9, -0.7, 0.3, -0.45)
PALM_FROM_PAD = [
    [-0.21363309986217174, -0.975879133059933, -0.044953490425918084, 24.047098887183388],
    [-0.06891486454200951, -0.03084672596163135, 0.9971455364903383, -128.83199990535462],
    [-0.9744801896849604, 0.21612125567755203, -0.06066269657641694, 105.84612219110524],
    [0.0, 0.0, 0.0, 1.0],
]
THUMB_RELEASE = 0.012
LITTLE_RELEASE = 0.025
UNLOAD_LEAD = 59
UNLOAD_TICKS = 81
LOWER_TICKS = 340
# fmt: on


def hold(q, ticks):
    return np.tile(q, (ticks, 1))


def move(robot, side, q, target, ticks):
    """Translate and rotate the palm while preserving the current finger targets."""
    links, axes, mount = robot.arms[side]
    home = robot.home[side, :7]
    start = forward(links, axes, q[:7] - home)[-1] @ mount
    origin = (start[:3, 3] - DESK) * 1000
    turn = Rotation.from_matrix(target[:3, :3] @ start[:3, :3].T).as_rotvec()
    path = []
    for u in joint_spline([0.0], (ticks, [1.0]))[:, 0]:
        goal = np.eye(4)
        goal[:3, :3] = Rotation.from_rotvec(u * turn).as_matrix() @ start[:3, :3]
        goal[:3, 3] = DESK + (origin + u * (target[:3, 3] - origin)) * 0.001
        chain = links.copy()
        chain[:, :3, :3] = (
            links[:, :3, :3] @ Rotation.from_rotvec(axes * (q[:7] - home)[:, None]).as_matrix()
        )
        low, high = robot.bounds[side, :7].T - q[:7]
        delta = reach(chain, axes, mount, low, high, goal)
        require(delta is not None, "Unreachable plate wipe pose")
        q = q.copy()
        q[:7] += delta
        path.append(q)
    return np.stack(path)


def arm_path(start, fingers, knots):
    return joint_spline(start, *((ticks, np.r_[arm, fingers]) for ticks, arm in knots))


def pickup(robot, side, approach, target, fingers):
    close_in = move(robot, side, approach[-1], np.array(target), 45)
    grip = joint_spline(close_in[-1], (38, np.r_[close_in[-1, :7], fingers]))
    return np.vstack([approach, close_in, grip, hold(grip[-1], 7)])


def scrub(robot, ready, frame, profile):
    # Sweep along local Y. Small differences in approach height compensate
    # for elastic deflection as the direction of friction reverses.
    ticks, x, height, out, back, slope = profile
    frame = np.array(frame)
    rows = [np.r_[ready, SPONGE_HELD][None]]

    def line(n, y, z):
        offset = np.array(PALM_FROM_PAD)
        offset[:3, 3] += [x, y, z]
        rows.append(move(robot, 1, rows[-1][-1], frame @ offset, n))

    line(33, -17, height + 9)
    line(21, -17, height)
    for begin, end, bias in ((-17, 35, out), (35, -17, back)):
        for u in joint_spline([0.0], (ticks, [1.0]))[:, 0]:
            y = begin + u * (end - begin)
            z = height + np.sin(u * np.pi) * bias + slope * (y + 17) / 52
            line(1, y, z)
    line(26, -17, height + 12)
    line(32, -17, height + 62)
    return np.vstack(rows)


def plan(robot):
    left = pickup(robot, 0, arm_path(robot.home[0], RIM_OPEN, RIM_APPROACH), RIM_PALM, RIM_HELD)
    right = pickup(
        robot,
        1,
        joint_spline(robot.home[1], (145, np.r_[SPONGE_APPROACH, SPONGE_OPEN])),
        SPONGE_PALM,
        SPONGE_HELD,
    )
    high = np.array(SPONGE_PALM)
    high[:3, 3] += [-20, 22, 80]
    raise_pad = move(robot, 1, right[-1], high, 54)
    right = np.vstack([right, raise_pad, hold(raise_pad[-1], 22)])
    lift = arm_path(left[-1], RIM_HELD, LIFT)
    turn = arm_path(lift[-1], RIM_HELD, TURN)
    inside = scrub(robot, INSIDE_READY, INSIDE_FRAME, INSIDE_STROKE)
    outside = scrub(robot, OUTSIDE_READY, OUTSIDE_FRAME, OUTSIDE_STROKE)
    park = np.r_[PARK, SPONGE_HELD]

    start = len(left) + len(lift) - 15
    shift = start + len(inside)
    flip = shift + 41
    bottom = flip + len(turn) + 8
    up = bottom + len(outside) + 46
    carry = np.vstack(
        [
            left,
            lift,
            hold(lift[-1], flip - len(left) - len(lift)),
            turn,
            hold(turn[-1], up - flip - len(turn)),
            turn[::-1],
        ]
    )
    # Adjust the grip before rolling, keeping the thumb opposed to the
    # supporting fingers while the sponge clears the rim.
    for joint, ticks, amount in ((25, 40, LITTLE_RELEASE), (9, 55, THUMB_RELEASE)):
        carry[shift : shift + ticks, joint] -= joint_spline([0.0], (ticks, [amount]))[:, 0]
        carry[shift + ticks :, joint] -= amount

    # Reverse the lift more slowly. Unload progressively onto the table.
    reverse = np.linspace(len(lift) - 1, 0, LOWER_TICKS)
    lower = np.column_stack([np.interp(reverse, np.arange(len(lift)), row) for row in lift.T])
    lower[:, 7:] = carry[-1, 7:]
    opening = len(carry) + len(lower) - UNLOAD_LEAD
    # Omit the closing stroke and the seven-tick grasp dwell on withdrawal.
    retreat = left[: -(38 + 7)][::-1]
    dish = np.vstack(
        [
            carry,
            lower,
            hold(retreat[0], UNLOAD_TICKS - UNLOAD_LEAD + 15),
            retreat,
            hold(robot.home[0], 198),
        ]
    )
    dish[opening : opening + UNLOAD_TICKS, 7:] = joint_spline(
        carry[-1, 7:], (UNLOAD_TICKS, RIM_OPEN)
    )
    # Readjust the little finger on the return trip. Release this bias
    # together with the rest of the pinch as the plate settles.
    bias = np.array(SHIFT_BACK)
    slide = joint_spline([0.0], (88, [1.0]))
    shift_back = up - 20
    shifted = shift_back + len(slide)
    dish[shift_back:shifted, 24:28] += slide * bias
    dish[shifted:opening, 24:28] += bias
    dish[opening : opening + UNLOAD_TICKS, 24:28] += (
        joint_spline([1.0], (UNLOAD_TICKS, [0.0])) * bias
    )
    pad = np.vstack(
        [
            right,
            hold(right[-1], start - len(right) - 132),
            joint_spline(right[-1], (132, inside[0])),
            inside,
            joint_spline(inside[-1], (85, park)),
            hold(park, bottom - shift - 165),
            joint_spline(park, (80, outside[0])),
            outside,
            joint_spline(outside[-1], (80, park)),
            joint_spline(park, (91, right[-1])),
        ]
    )
    pad = np.vstack(
        [
            pad,
            hold(pad[-1], len(carry) - len(pad) + len(lower) - 13),
            right[::-1],
        ]
    )
    pad = np.vstack([pad, hold(pad[-1], len(dish) - len(pad))])
    commands = np.stack([dish, pad], axis=1)
    require(
        (commands - robot.bounds[:, :, 0] >= -1e-8).all()
        and (commands - robot.bounds[:, :, 1] <= 1e-8).all()
        and np.abs(np.diff(commands, axis=0)).max() * 60 < 2,
        "Unsafe joint trajectory",
    )
    stages = [
        (170, "Approach"),
        (len(left), "Pinch rim and sponge"),
        (start, "Lift"),
        (shift, "Wipe inside"),
        (flip, "Adjust grip"),
        (bottom, "Turn plate"),
        (up, "Wipe underside"),
        (len(carry), "Turn upright"),
        (opening, "Lower plate"),
        (len(carry) + len(lower) + 110, "Set both down"),
        (len(dish) - 150, "Withdraw"),
        (len(dish), "Settle"),
    ]
    return [
        (next(name for end, name in stages if i < end), q.reshape(56))
        for i, q in enumerate(commands)
    ]
