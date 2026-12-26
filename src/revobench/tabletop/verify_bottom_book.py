"""Replay the three-body stack and all robot contacts at 480 Hz, in tabletop mm."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_31_bottom_book"
BODIES = ("book", "notebook", "clock")
MASSES = np.array([0.49, 0.15, 0.125])
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
RATE = 480
HOLD = 2 * RATE + 1
ORIGIN = np.array([0, 0.60, 0.8225])
MODELS = Path(__file__).parents[1] / "models"
PHASES = (
    (32, "Gravity"),
    (140, "Reach"),
    (199, "Straddle notebook"),
    (239, "Grip notebook"),
    (278, "Unload"),
    (310, "Engage book"),
    (408, "Draw clear"),
    (458, "Release book"),
    (519, "Lower stack"),
    (547, "Release notebook"),
    (718, "Withdraw"),
    (850, "Settle"),
)
# Inclusive 60 Hz ticks. Include the lift, unsupported carry and touchdown
# on the left, and the loaded press before and after the draw on the right.
WORK = ((224, 524), (296, 416))
TICKS = PHASES[-1][0]
N = 8 * TICKS
START = slice(RATE // 4, RATE // 2)
REST = slice(-HOLD, None)
DRAW = slice(310 * 8, 408 * 8)


@lru_cache
def expected_links():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


@lru_cache
def geometry():
    """Projection extrema of the actual scans, including the bookmark."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / (TASK + ".usdc")))
    root = stage.GetPrimAtPath("/World/Objects")

    def points(name, part):
        mesh = root.GetChild(name).GetChild(part)
        return np.asarray(mesh.GetAttribute("points").Get(), dtype=float) * 1000

    def hull(v):
        return v[ConvexHull(v).vertices]

    journal = points("notebook", "journal")
    ribbon = points("notebook", "ribbon")
    clock = points("clock", "clock_mesh")
    feet = clock[clock[:, 2] <= clock[:, 2].min() + 0.3]
    return (
        hull(points("book", "book_mesh")),
        hull(np.vstack((journal, ribbon))),
        hull(feet),
        journal.max(0),
    )


def array(value, shape, name):
    a = np.asarray(value, dtype=float)
    require(a.shape == shape and np.isfinite(a).all(), f"Invalid {name}")
    return a


def measure(poses):
    poses = array(poses, (N, 3, 7), "object poses")
    pos = (poses[:, :, :3] - ORIGIN) * 1000
    q = poses[:, :, 3:]
    require(np.allclose(np.linalg.norm(q, axis=2), 1, atol=1e-5), "Invalid object orientation")
    rot = Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(N, 3, 3, 3)
    require(np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 1, "Object jumped")
    require(np.abs(np.diff(rot, axis=0)).max() < 0.05, "Discontinuous rotation")
    return pos, rot


def contacts(data, links, pos, rot):
    """Resolve the load on each supported body using the order of the two actors."""
    rows = np.asarray(data["contacts"], dtype=float)
    pairs = data["pairs"]
    require(
        rows.ndim == 2 and rows.shape[1] == 10 and len(rows) and np.isfinite(rows).all(),
        "Invalid contact reports",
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
    supports = (("book", "desk"), ("notebook", "book"), ("clock", "notebook"), ("notebook", "desk"))
    support = np.zeros((N, len(supports)))
    touching = np.zeros((N, 2), dtype=bool)
    pads = np.zeros((N, 2, 5))
    depths = {}
    for k, (a, b, kind, _, _) in enumerate(pairs):
        c = rows[pair == k]
        t = c[:, 0].astype(int) - 1
        key = (a, b, kind)
        depths[key] = max(depths.get(key, 0), float(c[:, 3].max()))
        if a in links or b in links:
            link, obj = (a, b) if a in links else (b, a)
            require(obj != "clock", "Robot touched clock")
            if obj == "desk" or obj in links:
                continue  # Checked by verify_motion, for rigid and soft pairs alike.
            require(obj in ("notebook", "book"), "Unknown robot contact")
            j = int(obj == "book")
            side, _, rest = link.partition("_")
            finger = rest.partition("_")[0]
            require(side == SIDES[j] and finger in DIGITS, "Wrong hand or arm on object")
            touching[t, j] = True
            if kind == "soft":
                require(link.endswith("_DIP_Link"), "Unexpected compliant contact")
                body = BODIES.index(obj)
                points = (c[:, 7:] - ORIGIN) * 1000
                local = np.einsum("ni,nij->nj", points - pos[t, body], rot[t, body])
                if j == 0:
                    # The thumb opposes the other fingers across the 106 mm spine.
                    edge = -local[:, 1] if finger == "thumb" else local[:, 1]
                    require((edge >= 48).all(), "Not gripping opposite notebook edges")
                else:
                    # Press only the exposed upper cover, past the notebook's edge.
                    require(
                        (local[:, 2] >= 10).all() and (local[:, 0] >= 20).all(),
                        "Right hand outside exposed cover",
                    )
                np.add.at(pads[:, j, DIGITS.index(finger)], t, c[:, 2])
        else:
            order = (a, b) if (a, b) in supports else (b, a)
            require(kind == "rigid" and order in supports, "Unexpected support")
            sign = 1 if order[0] == a else -1
            np.add.at(support[:, supports.index(order)], t, sign * c[:, 2] * c[:, 6])
    return support, touching, pads, depths


def tilt(rotation):
    return np.rad2deg(np.arccos(np.clip(rotation[:, 2, 2], -1, 1)))


def clock_limits(pos, rot):
    inv = rot[:, 1].transpose(0, 2, 1)
    relative = inv @ rot[:, 2]
    offset = np.einsum("nij,nj->ni", inv, pos[:, 2] - pos[:, 1])
    drift = np.linalg.norm(offset - offset[0], axis=1).max()
    absolute = tilt(rot[:, 2]).max()
    angle = tilt(relative).max()
    require(drift <= 20, f"Clock slipped {drift:.3f} mm")
    require(max(absolute, angle) <= 15, "Clock tilted more than 15 degrees")
    # The foot contact patches must stay inside the pages, excluding the ribbon.
    _, _, feet, cover = geometry()
    margin = min(
        cover[i] - np.abs(relative[:, i] @ feet.T + offset[:, i, None]).max() for i in (0, 1)
    )
    require(margin >= 0, "Clock feet outside notebook")
    base = (relative[:, 2] @ feet.T).min(1) + offset[:, 2]
    require(np.abs(base - cover[2]).max() <= RIGID_MM, "Clock lost notebook support")
    return {
        "clock_shift_mm": float(drift),
        "clock_tilt_deg": float(absolute),
        "clock_relative_tilt_deg": float(angle),
        "clock_foot_margin_mm": float(margin),
        "robot_clock_contacts": 0,
    }


def check_rest(pos, rot, support, touching, joints, home):
    require(len(pos) >= HOLD, "Need two seconds of terminal samples")
    require(not touching[REST].any(), "Hands still touching")
    require(np.max(np.abs(joints[REST] - home)) < 0.01, "Robot did not withdraw")
    expected = MASSES.copy()
    expected[1] += MASSES[2]
    normal = support[REST][:, [0, 3, 2]]
    require((normal > 0.01).all(), "Missing final support")
    require(np.allclose(normal.mean(0), 9.81 * expected, rtol=0.05), "Incorrect final loads")
    drift = np.linalg.norm(pos[REST] - pos[-1], axis=2).max(0)
    change = rot[REST] @ rot[-1].transpose(0, 2, 1)
    spin = Rotation.from_matrix(change.reshape(-1, 3, 3)).magnitude()
    require(drift.max() <= 1 and spin.max() <= np.deg2rad(1), "Unsettled stack or book")
    return {
        "settle_s": (HOLD - 1) / RATE,
        "settle_max_mm": float(drift.max()),
        "settle_max_deg": float(np.rad2deg(spin.max())),
        "final_support_N": dict(zip(BODIES, normal.mean(0).tolist(), strict=True)),
    }


def check_path(pos, rot, support, touching, pads):
    desk, stack, clock, landed = support.T
    weight = MASSES[::-1].cumsum()[::-1] * 9.81
    require(not touching[: RATE // 2].any(), "Disturbed initial stack")
    require(
        (support[START, :3] > 0.01).all()
        and np.allclose(support[START, :3].mean(0), weight, rtol=0.05)
        and not landed[START].any(),
        "Missing initial three-body support",
    )
    require((desk > 0.01).all(), "Book lifted from desk")
    require((clock.reshape(-1, 8).mean(1) > 0.01).all(), "Clock lost contact")
    book, note, _, _ = geometry()
    book_floor = pos[:, 0, 2] + (rot[:, 0, 2] @ book.T).min(1)
    note_floor = pos[:, 1, 2] + (rot[:, 1, 2] @ note.T).min(1)
    require(np.max(abs(book_floor)) <= RIGID_MM, "Book off desk")
    require(
        note_floor.min() >= -RIGID_MM and note_floor[REST].max() <= RIGID_MM, "Notebook off desk"
    )
    # The separating plane is vertical and normal to the pull. Test every
    # extreme point of each scan in its measured pose, including both yaws.
    book_left = pos[:, 0, 0] + (rot[:, 0, 0] @ book.T).min(1)
    note_right = pos[:, 1, 0] + (rot[:, 1, 0] @ note.T).max(1)
    gap = book_left - note_right
    require((gap[START] < -100).all(), "Insufficient initial overlap")
    require((gap[DRAW.stop - 1 :] > 0).all(), "Incomplete extraction")
    clear = np.flatnonzero(gap <= 0)[-1] + 1
    left, right = (np.flatnonzero(mask) for mask in touching.T)
    require(len(left) and len(right), "Missing hand contact")
    require(
        left[0] < right[0] < clear < right[-1] < left[-1],
        "Incorrect withdrawal order",
    )
    off = np.flatnonzero(stack > 0.005)[-1] + 1
    contact = np.flatnonzero(landed > 0.005)
    require(
        len(contact) and left[0] < off < right[0] and right[-1] < contact[0] < left[-1],
        "Lift before pulling, lower before releasing",
    )
    require(touching[off : contact[0] + 1, 0].all(), "Lost left grasp")
    require(not stack[off:].any(), "Notebook touched book again")
    require(touching[DRAW].all(), "Draw requires both hands")
    lift = pos[:, 1, 2] - pos[START, 1, 2].mean()
    top = pos[:, 0, 2] + (rot[:, 0, 2] @ book.T).max(1)
    require(abs(note_floor[START] - top[START]).max() <= RIGID_MM, "Initial stack gap")
    clearance = (note_floor - top)[DRAW].min()
    require(
        lift[DRAW].min() >= 10
        and lift.max() <= 20
        and clearance > 0
        and not landed[DRAW].any()
        and not stack[DRAW].any(),
        "No sustained unloaded draw",
    )
    drift = np.linalg.norm(pos[:, 1, :2] - pos[0, 1, :2], axis=1).max()
    require(drift < 10 and tilt(rot[:, 1]).max() < 5, "Unsteady notebook")
    descent = -np.diff(pos[right[-1] : contact[0] + 1, 1, 2]) * RATE
    require(descent.max() <= 120, "Dropped notebook")
    travel = pos[:, 0] - pos[0, 0]
    require(abs(travel[: right[0], 0]).max() < 1 and np.abs(travel[:, 1]).max() <= 10, "Book drift")
    require(travel[DRAW.stop - 1, 0] - travel[DRAW.start, 0] >= 140, "Insufficient horizontal draw")
    require((gap[REST] >= 15).all(), "Book still under notebook")
    for j, (first, last) in enumerate(WORK):
        active = pads[(first - 1) * 8 : last * 8, j] > 0.005
        require((active.sum(1) >= 3).all(), f"Lost {SIDES[j]} pad contact")
        if not j:
            require(active[:, 0].all(), "Thumb lost opposition")
    return {
        "book_travel_mm": float(travel[-1, 0]),
        "book_max_lateral_mm": float(abs(travel[:, 1]).max()),
        "final_gap_mm": float(gap[REST].min()),
        "initial_support_N": support[START, :3].mean(0).tolist(),
        "lift_mm": float(lift.max()),
        "draw_min_clearance_mm": float(clearance),
        "notebook_drift_mm": float(drift),
        "notebook_tilt_deg": float(tilt(rot[:, 1]).max()),
        "lowering_max_mm_s": float(descent.max()),
        "unloaded_s": float((contact[0] - off) / RATE),
        "cleared_at_step": int(clear + 1),
    }


def verify(data):
    require(
        data["task"] == TASK
        and data["rate_hz"] == RATE
        and tuple(data["body_order"]) == BODIES
        and data["ticks"] == data["plan_ticks"] == TICKS
        and np.array_equal(data["steps"], np.arange(1, N + 1)),
        "Incomplete or incorrect 480 Hz run",
    )
    links = frozenset(data["robot_links"])
    require(len(links) == 66 and links == expected_links(), "Incomplete robot reporting")
    require(np.allclose(array(data["masses_kg"], (3,), "masses"), MASSES), "Incorrect masses")
    require(
        np.allclose(
            array(data["materials"], (3, 3), "materials"),
            [[0.30, 0.25, 0], [0.85, 0.75, 0], [0.85, 0.75, 0]],
        ),
        "Wrong friction",
    )
    # PhysX encodes compliant stiffness as negative restitution in the tensor.
    hand = array(data["hand_materials"], (2, 3), "hand materials")
    require(np.allclose(hand, [[0.95, 0.85, -280], [0.95, 0.85, 0]]), "Missing silicone pads")
    pos, rot = measure(data["poses_m_xyzw"])
    support, touching, pads, depths = contacts(data, links, pos, rot)
    elbow = array(data["elbow_m"], (N, 2), "elbows")
    safety = verify_motion(elbow.max(), depths, links)
    hands = array(data["hands_m_xyzw"], (N, 2, 7), "hand poses")
    posture = {}
    for j, side in enumerate(SIDES):
        q = hands[:, j, 3:]
        posture[side] = verify_hand_posture(q, side, min_down=0.25)
        posture[side]["working"] = verify_hand_posture(q, side, touching[:, j], min_down=0.75)
    joints = array(data["joints_rad"], (N, 2, 28), "measured joints")
    home = array(data["home_rad"], (2, 28), "home")
    return {
        **clock_limits(pos, rot),
        **check_path(pos, rot, support, touching, pads),
        **check_rest(pos, rot, support, touching, joints, home),
        "safety": safety,
        "posture": posture,
        "steps": N,
    }


def verify_mt(ticks, depth_mm, pressure, *, rate=30):
    """Use the original optical maxima and the matching fingertip MT channels."""
    t = np.asarray(ticks)
    require(rate in (30, 60), "Unexpected MT frequency")
    stride = 60 // rate
    require(np.array_equal(t, np.arange(stride, TICKS + 1, stride)), "Missing or shifted MT frame")
    shape = (len(t), 2, 5)
    depth = array(depth_mm, shape, "MT depth")
    value = array(pressure, shape, "MT pressure")
    require((depth >= 0).all() and (value >= 0).all(), "Invalid MT values")
    result = {}
    for i, (first, last) in enumerate(WORK):
        active = (t >= first) & (t <= last)
        d, p = depth[active, i], value[active, i]
        valid = (d > 0.15) & (p > 0)
        count = valid.sum(1)
        require(count.min() >= 3, f"Lost multi-finger MT on {SIDES[i]}")
        result[SIDES[i]] = {
            "first_tick": first,
            "last_tick": last,
            "frames": int(active.sum()),
            "min_digits": int(count.min()),
            "min_third_depth_mm": float(np.sort(d * valid, axis=1)[:, -3].min()),
            "min_third_pressure": float(np.sort(p * valid, axis=1)[:, -3].min()),
            "peak_depth_mm": d.max(0).tolist(),
            "peak_pressure": p.max(0).tolist(),
        }
    return result
