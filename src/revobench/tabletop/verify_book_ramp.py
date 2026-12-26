"""Validate the ramp, its two supports and a hands-free downhill roll in tabletop mm."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_65_book_ramp_ball"
BODIES = ("ramp", "can", "tray", "golf")
MASSES = (0.245, 0.355, 0.48, 0.0455)
MATERIALS = ((0.68, 0.58, 0), (0.95, 0.85, 0), (0.72, 0.60, 0), (0.32, 0.25, 0))
START = ((-81, 322), (84, 530), (-246, 530), (189, 390))
SIZE = ((224, 108, 25), (68, 68, 90), (282, 214, 35))
RADIUS = 21.5
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
RATE = 480
ORIGIN = np.array([0, 0, 0.8225])
MODELS = Path(__file__).parents[1] / "models"
PHASES = (
    (30, "Settle"),
    (162, "Reach for book"),
    (206, "Straddle book"),
    (257, "Grip both edges"),
    (335, "Lift hardcover"),
    (391, "Tilt over can"),
    (439, "Set on rim and can"),
    (484, "Release book"),
    (560, "Clear ramp"),
    (599, "Reach for golf ball"),
    (644, "Grip golf ball"),
    (761, "Lift to ramp"),
    (806, "Lower to high end"),
    (815, "Release ball"),
    (843, "Free roll"),
    (921, "Roll into tray"),
    (1030, "Withdraw"),
    (1200, "Settle in tray"),
)
# Inclusive 60 Hz ticks, from sustained opposition through the end of placement.
WORK = ((238, 440), (636, 806))
TICKS = PHASES[-1][0]
N = 8 * TICKS
HOLD = 2 * RATE + 1
REST = slice(-HOLD, None)
TARGETS = ("ramp", "golf")


@lru_cache
def expected_links():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def array(value, shape, name):
    a = np.asarray(value, dtype=float)
    require(a.shape == shape and np.isfinite(a).all(), f"Invalid {name}")
    return a


def local(points, centers, rotations):
    return np.einsum("ni,nij->nj", points - centers, rotations)


def measure(poses):
    poses = array(poses, (N, 4, 7), "object poses")
    pos = (poses[:, :, :3] - ORIGIN) * 1000
    q = poses[:, :, 3:]
    require(np.allclose(np.linalg.norm(q, axis=2), 1, atol=1e-5), "Invalid rotations")
    rot = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(N, 4, 3, 3)
    require(
        (np.linalg.norm(np.diff(pos, axis=0), axis=2).max(0) < [1, 1, 1, 3]).all()
        and np.max(abs(np.diff(rot, axis=0))) < 0.12,
        "Discontinuous motion",
    )
    return pos, rot


def contacts(data, links, pos, rot):
    """Attribute each compressive report once, in the measured body frames."""
    rows = np.asarray(data["contacts"], dtype=float)
    pairs = data["pairs"]
    require(
        rows.ndim == 2 and rows.shape[1] == 10 and len(rows) and np.isfinite(rows).all(),
        "Missing contact reports",
    )
    step, pair, force = rows[:, :3].T
    require(
        (np.diff(step) >= 0).all()
        and np.array_equal(step, step.astype(int))
        and 1 <= step[0] <= step[-1] <= N
        and np.array_equal(np.unique(pair), np.arange(len(pairs)))
        and (force >= 0).all()
        and np.allclose(np.linalg.norm(rows[:, 4:7], axis=1), 1, atol=1e-4),
        "Invalid contact indices or forces",
    )
    # Order matters. The first body receives support from the second body.
    supports = [(obj, "desk") for obj in BODIES] + [
        ("ramp", "can"),
        ("ramp", "tray"),
        ("golf", "ramp"),
        ("golf", "tray"),
    ]
    load = {key: np.zeros(N) for key in supports}
    touch = np.zeros((N, 2), dtype=bool)
    pads = np.zeros((N, 2, 5))
    depths = {}

    def points(j, contact, indices):
        return local((contact[:, 7:] - ORIGIN) * 1000, pos[indices, j], rot[indices, j])

    for k, (a, b, kind, sa, sb) in enumerate(pairs):
        c = rows[pair == k]
        t = c[:, 0].astype(int) - 1
        key = (a, b, kind)
        depths[key] = max(depths.get(key, 0.0), float(c[:, 3].max()))

        if a in links or b in links:
            link, obj = (a, b) if a in links else (b, a)
            if obj == "desk" or obj in links:
                continue  # Handled by verify_motion for the full robot.
            parts = link.split("_")
            require(
                obj in TARGETS
                and parts[0] == SIDES[TARGETS.index(obj)]
                and parts[1] in DIGITS
                and link.endswith("_DIP_Link"),
                "Wrong hand, link or object",
            )
            j = TARGETS.index(obj)
            digit = DIGITS.index(parts[1])
            touch[t, j] = True
            if j == 0:
                edge = points(0, c, t)[:, 1] * (-1 if digit == 0 else 1)
                require((abs(edge - SIZE[0][1] / 2) < 2).all(), "Must grip opposite book edges")
            if kind == "soft":
                np.add.at(pads[:, j, digit], t, c[:, 2])
            continue

        order = (a, b) if (a, b) in load else (b, a)
        require(kind == "rigid" and order in load, "Unexpected object contact")
        sign = 1 if a == order[0] else -1
        below = sb if sign == 1 else sa
        if order == ("ramp", "can"):
            book, can = points(0, c, t), points(1, c, t)
            require(
                (book[:, 0] > 55).all()
                and (book[:, 2] < -10).all()
                and (can[:, 2] > SIZE[1][2] / 2 - 2).all(),
                "Can lid must support the high end",
            )
        if order == ("ramp", "tray"):
            book = points(0, c, t)
            require(
                below == "entry"
                and (points(2, c, t)[:, 2] > SIZE[2][2] / 2 - 2).all()
                and (book[:, 0] < -95).all()
                and (book[:, 2] < -10).all(),
                "Tray rim must support the low end",
            )
        if order == ("golf", "ramp"):
            require((points(0, c, t)[:, 2] > 10).all(), "Ball off cover")
        if order == ("golf", "tray") and below != "floor":
            continue  # Wall impacts do not count as floor support.
        np.add.at(load[order], t, sign * c[:, 2] * c[:, 6])
    return load, touch, pads, depths


def check_grasps(touch, pads):
    intervals = []
    for j, (first, last) in enumerate(WORK):
        idx = np.flatnonzero(touch[:, j])
        require(
            len(idx) and idx[0] < first * 8 and idx[-1] >= last * 8 and (np.diff(idx) == 1).all(),
            f"Missing grasp or recontact by {SIDES[j]} hand",
        )
        active = pads[(first - 1) * 8 : last * 8, j] > 0.005
        require(active[:, 0].all() and (active.sum(1) >= 3).all(), "Lost opposing fingers")
        intervals.append((int(idx[0]), int(idx[-1])))
    require(intervals[0][1] + RATE < intervals[1][0], "Release ramp before picking up ball")
    return intervals


def check_ramp(pos, rot, load, intervals):
    """Flat start, unsupported carry, then continuous two-ended support."""
    (grip, off), (pickup, _) = intervals
    desk = load["ramp", "desk"]
    high, low = load["ramp", "can"], load["ramp", "tray"]
    angle = np.degrees(np.arcsin(np.clip(rot[:, 0, 2, 0], -1, 1)))
    initial = slice(RATE // 4, grip)
    require(
        grip > RATE // 2
        and np.allclose(pos[initial, :, :2], START, atol=1)
        and (abs(pos[initial, 0, 2] - SIZE[0][2] / 2) < RIGID_MM).all()
        and (rot[initial, 0, 2, 2] > np.cos(np.radians(1))).all()
        and (desk[initial] > 0).all()
        and not high[:grip].any()
        and not low[:grip].any(),
        "Book must start flat on desk",
    )
    weight = np.array(MASSES) * 9.81
    for j, obj in enumerate(BODIES):
        require(
            np.isclose(load[obj, "desk"][initial].mean(), weight[j], rtol=0.05),
            "Missing initial desk support",
        )
    airborne = np.flatnonzero(desk > 0)[-1] + 1
    landing = np.flatnonzero((high > 0) | (low > 0))
    require(
        len(landing)
        and grip < airborne
        and airborne + RATE // 2 < landing[0] < off
        and pos[airborne : landing[0], 0, 2].max() > 90
        and np.linalg.norm(pos[off, 0, :2] - pos[grip, 0, :2]) > 150,
        "Missing hand-built ramp",
    )
    stable = slice(off + 1, None)
    pitch = angle[stable]
    tilt = np.degrees(np.arccos(np.clip(rot[stable, 0, 2, 2], -1, 1)))
    require(
        ((10 <= tilt) & (tilt <= 35)).all()
        and ((10 <= pitch) & (pitch <= 35)).all()
        and (abs(rot[stable, 0, 2, 1]) < np.sin(np.radians(3))).all(),
        "Ramp outside 10-35 degrees or banked",
    )
    for name in ("can", "tray"):
        require((load[name, "desk"] > 0.05).all(), "Lost desk support for " + name)
    require(
        (high[stable] > 0.05).all() and (low[stable] > 0.05).all(),
        "Ramp lost can or rim support",
    )
    for window in (slice(off + 1, pickup), REST):
        require(np.isclose((high + low)[window].mean(), weight[0], rtol=0.05), "Ramp load")
    drift = np.linalg.norm(pos[stable, :3] - pos[off, :3], axis=2).max(0)
    require(
        drift.max() < 2
        and np.ptp(pitch) < 1
        and (rot[:, 1:3, 2, 2] > 0.999).all()
        and np.linalg.norm(pos[:, 1:3] - pos[0, 1:3], axis=2).max() < 2,
        "Ramp collapsed or supports moved",
    )
    return {
        "book_lift_mm": float(pos[:off, 0, 2].max() - pos[grip, 0, 2]),
        "unsupported_carry_s": float((landing[0] - airborne) / RATE),
        "ramp_deg": [float(pitch.min()), float(pitch.max())],
        "support_min_N": [float(high[stable].min()), float(low[stable].min())],
        "support_final_N": [float(high[REST].mean()), float(low[REST].mean())],
        "ramp_can_tray_max_shift_mm": drift.tolist(),
    }


def check_roll(pos, rot, velocity, load, interval):
    """Test a continuous, accelerating roll against spin and displacement independently."""
    pickup, off = interval
    desk = np.flatnonzero(load["golf", "desk"] > 0)
    cover = np.flatnonzero(load["golf", "ramp"] > 0)
    floor = np.flatnonzero(load["golf", "tray"] > 0)
    ball = pos[:, 3]
    require(
        len(cover)
        and len(floor)
        and len(desk)
        and pickup < desk[-1] < off
        and np.allclose(ball[:pickup], [*START[3], RADIUS], atol=1)
        and ball[pickup:off, 2].max() > 130,
        "No golf ball pickup",
    )
    first, last, landed = int(cover[0]), int(cover[-1]), int(floor[0])
    on_book = local(ball, pos[:, 0], rot[:, 0])
    require(
        first <= off <= first + 12
        and np.linalg.norm(on_book[off] - on_book[first]) < 1
        and np.linalg.norm(velocity[off, :3]) < 0.08
        and 60 < on_book[off, 0] < 108,
        "Release gently at the high end without pushing",
    )
    free = slice(off + 1, last + 1)
    path = on_book[free]
    require(
        len(path) >= RATE // 4
        and (np.diff(cover) == 1).all()
        and (np.diff(path[:, 0]) < 0).all()
        and path[-1, 0] < -100
        and abs(path[:, 1]).max() < SIZE[0][1] / 2 - RADIUS
        and abs(path[:, 2] - SIZE[0][2] / 2 - RADIUS).max() <= RIGID_MM,
        "Missing continuous downhill roll on the cover",
    )
    # The book rises along local +X. For rolling without slip, travel along
    # -X must match rotation about -Y, with the ramp itself at rest.
    downhill = -rot[free, 0, :, 0]
    axis = -rot[free, 0, :, 1]
    speed = (velocity[free, :3] * downhill).sum(1) * 1000
    surface = (velocity[free, 3:] * axis).sum(1) * RADIUS
    travel = path[0, 0] - path[-1, 0]
    orientation = rot[free, 3]
    turns = Rotation.from_matrix(orientation[1:] @ orientation[:-1].transpose(0, 2, 1))
    arc = (turns.as_rotvec() * axis[1:]).sum() * RADIUS
    drop = ball[off + 1, 2] - ball[last, 2]
    # Solid sphere kinetic energy from the measured vertical drop, in mm/s.
    ideal = np.sqrt((10 / 7) * 9810 * max(0, drop))
    require(
        travel >= 160
        and abs(arc / travel - 1) < 0.05
        and np.max(abs(speed - surface)) < 30
        and np.max(abs(-np.diff(path[:, 0]) * RATE - speed[1:])) < 10
        and speed[0] < 100
        and (np.diff(speed) > -1).all()
        and drop > 25
        and abs(speed[-1] - ideal) < 0.12 * ideal,
        "Ball slid, stalled or was propelled",
    )
    require(
        last < landed <= last + RATE // 8 and (np.diff(ball[last:landed, 0]) < 0).all(),
        "Ball did not enter tray directly",
    )
    return {
        "release_step": off + 1,
        "roll_end_step": last + 1,
        "tray_step": landed + 1,
        "release_speed_mm_s": float(np.linalg.norm(velocity[off, :3]) * 1000),
        "free_travel_mm": float(travel),
        "rolled_arc_mm": float(arc),
        "max_slip_mm_s": float(abs(speed - surface).max()),
        "descent_mm": float(drop),
        "exit_speed_mm_s": float(speed[-1]),
    }


def check_rest(pos, rot, velocity, floor):
    """Keep the ball in the scan's inner basin from first landing to the end."""
    require(len(pos) >= HOLD, "Need two seconds of samples")
    hit = np.flatnonzero(floor > 0)
    require(len(hit) and hit[0] <= len(pos) - HOLD, "Missing two seconds in tray")
    # Local coordinates measured from the tray centre. The inner walls rise
    # at roughly 115 and 92 mm, the floor is 5 mm below the centre.
    inside = local(pos[:, 3], pos[:, 2], rot[:, 2])[hit[0] :]
    require(
        (abs(inside[:, :2]) <= [99, 75]).all()
        and (inside[:, 2] >= 15).all()
        and (inside[:, 2] <= 34).all(),
        "Ball outside tray after entry",
    )
    drift = np.linalg.norm(pos[REST, 3] - pos[-1, 3], axis=1).max()
    turn = Rotation.from_matrix(rot[REST, 3] @ rot[-1, 3].T).magnitude().max()
    speed = np.linalg.norm(velocity[REST, :3], axis=1).max() * 1000
    require(
        (floor[REST] > 0.05).all()
        and np.isclose(floor[REST].mean(), MASSES[3] * 9.81, rtol=0.05)
        and drift < 1
        and speed < 2
        and turn < np.deg2rad(1)
        and np.linalg.norm(velocity[REST, 3:], axis=1).max() < 0.1,
        "Ball not at rest on tray floor for two seconds",
    )
    return {
        "settle_s": (HOLD - 1) / RATE,
        "settle_max_mm": float(drift),
        "settle_max_deg": float(np.degrees(turn)),
        "settle_max_mm_s": float(speed),
        "final_in_tray_mm": inside[-1].tolist(),
    }


def verify(data):
    require(
        data["task"] == TASK
        and data["rate_hz"] == RATE
        and tuple(data["body_order"]) == BODIES
        and data["ticks"] == data["plan_ticks"] == TICKS
        and np.array_equal(data["steps"], np.arange(1, N + 1)),
        "Incomplete 480 Hz run",
    )
    links = frozenset(data["robot_links"])
    require(len(links) == 66 and links == expected_links(), "Incomplete robot reporting")
    require(np.allclose(array(data["masses_kg"], (4,), "masses"), MASSES), "Wrong masses")
    require(
        np.allclose(array(data["materials"], (4, 3), "materials"), MATERIALS), "Wrong materials"
    )
    hand = array(data["hand_materials"], (2, 3), "hand materials")
    require(np.allclose(hand, [[0.95, 0.85, -280], [0.95, 0.85, 0]]), "Missing silicone pads")
    pos, rot = measure(data["poses_m_xyzw"])
    velocity = array(data["ball_velocity"], (N, 6), "ball velocity")
    load, touch, pads, depths = contacts(data, links, pos, rot)
    elbow = array(data["elbow_m"], (N, 2), "elbows")
    safety = verify_motion(elbow.max(), depths, links)
    intervals = check_grasps(touch, pads)
    hands = array(data["hands_m_xyzw"], (N, 2, 7), "hands")
    posture = {}
    for j, side in enumerate(SIDES):
        q = hands[:, j, 3:]
        posture[side] = verify_hand_posture(q, side, min_down=0.25)
        posture[side]["working"] = verify_hand_posture(q, side, touch[:, j], min_down=0.75)
        first, last = WORK[j]
        work = slice((first - 1) * 8, last * 8)
        palm = (hands[work, j, :3] - ORIGIN) * 1000
        target = pos[work, BODIES.index(TARGETS[j])]
        offset = local(target, palm, Rotation.from_quat(q[work]).as_matrix())
        require(
            np.linalg.norm(palm[-1] - palm[0]) > 150
            and np.linalg.norm(offset - offset[0], axis=1).max() < 10
            and np.linalg.norm(offset, axis=1).max() < 200,
            f"Object did not travel in the {side} grasp",
        )
    joints = array(data["joints_rad"], (N, 2, 28), "measured joints")
    home = array(data["home_rad"], (2, 28), "home")
    require(
        np.max(abs(joints[REST] - home)) < 0.01 and not touch[REST].any(), "Withdraw both hands"
    )
    return {
        "steps": N,
        "safety": safety,
        "posture": posture,
        "book_release_step": intervals[0][1] + 1,
        **check_ramp(pos, rot, load, intervals),
        **check_roll(pos, rot, velocity, load, intervals[1]),
        **check_rest(pos, rot, velocity, load["golf", "tray"]),
    }


def verify_mt(ticks, depth_mm, pressure, *, sensor_steps, rate=30):
    """Use raw TacMap maxima and pressure from the matching fingertip channels."""
    require(rate in (30, 60), "Unexpected MT rate")
    t = np.asarray(ticks)
    stride = 60 // rate
    require(np.array_equal(t, np.arange(stride, TICKS + 1, stride)), "Missing or shifted MT frame")
    require(
        np.array_equal(sensor_steps, np.repeat((t * 8)[:, None], 2, axis=1)),
        "MT and physics are out of sync",
    )
    shape = (len(t), 2, 5)
    depth = array(depth_mm, shape, "MT depth")
    values = array(pressure, shape, "MT pressure")
    require((depth >= 0).all() and (values >= 0).all(), "Negative MT value")
    metrics = {"lag_ticks": 0}
    for j, (first, last) in enumerate(WORK):
        active = (t >= first) & (t <= last)
        d, p = depth[active, j], values[active, j]
        valid = (d > 0.15) & (p > 0)
        count = valid.sum(1)
        require(count.min() >= 3 and valid[:, 0].all(), "Lost multi-finger MT on " + SIDES[j])
        metrics[SIDES[j]] = {
            "first_tick": first,
            "last_tick": last,
            "frames": int(active.sum()),
            "min_digits": int(count.min()),
            "min_third_depth_mm": float(np.sort(d * valid, axis=1)[:, -3].min()),
            "min_third_pressure": float(np.sort(p * valid, axis=1)[:, -3].min()),
        }
    return metrics
