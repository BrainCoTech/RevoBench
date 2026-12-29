"""Measure the loaded carry from individual PhysX contacts and poses."""

from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_91_loaded_skillet_support"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("skillet", "lemon", "coaster")
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
MASSES = (0.8998582, 0.085, 0.350)
GRIP = (0.95, 0.85, 0.0)
FLOOR = (0.38, 0.32, 0.0)
FRUIT = (0.35, 0.30, 0.0)
STONE = (0.65, 0.55, 0.0)
HZ, SUBSTEPS = 480, 8
DESK = np.array([0, 0, 0.8225])
START = np.array([[-40.0, 425.0, 0.2], [-40.0, 425.0, 30.9], [-245.0, 520.0, 0.2]])
# Handle direction in the scan frame, then initial placement on the worktop.
YAW = -5.0
START_YAW = -15.0
REST = 2 * HZ


# Inside the start of the curved heel. The intact inner wall is at about 129 mm.
RADIUS = 110.0
HEIGHT = 15.0


@lru_cache
def geometry():
    """Recover the real scanned vertex clouds, independently of the motion plan."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    hulls = []
    for name in BODIES:
        obj = stage.GetPrimAtPath("/World/Objects/" + name)
        v = np.vstack([np.asarray(p.GetAttribute("points").Get()) for p in obj.GetChildren()])
        v = np.unique(v.astype(float), axis=0) * 1000
        hulls.append(v[ConvexHull(v).vertices])
    return hulls


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def lowest(pos, rot):
    """Height of the real lowest skillet vertex, including any pitch and roll."""
    vertices = geometry()[0]
    return pos[:, 0, 2] + (rot[:, 0, 2] @ vertices.T).min(1)


def excursion(pos, rot, i):
    """Maximum displacement from the final pose over the entire scanned surface."""
    vertices = geometry()[i]
    worst = 0.0
    for j in range(0, len(pos), 128):
        window = slice(j, j + 128)
        delta = rot[window, i] - rot[-1, i]
        motion = vertices @ delta.transpose(0, 2, 1) + pos[window, i, None] - pos[-1, i]
        worst = max(worst, np.linalg.norm(motion, axis=-1).max())
    return float(worst)


def check_grips(rows, anchors, pos, rot, links):
    """Localize contacts on the scanned handle, inside wall and lower outside."""
    require(rows, "No grasp contacts")
    a = np.asarray(rows)
    t, hand, digit, slot = a[:, :4].astype(int).T
    point = a[:, 4:7]
    local = np.einsum("ni,nij->nj", (point - DESK) * 1000 - pos[t, 0], rot[t, 0])
    # Undo the scan's mounting yaw, so the handle runs along positive X.
    x, y, z = (local @ Rotation.from_euler("z", YAW, degrees=True).as_matrix()).T
    radius = np.hypot(x, y)
    require(
        np.linalg.norm(links[t, slot, :3] - point, axis=1).max() < 0.041,
        "Contact too far from digit",
    )
    right = hand == 1
    thumb = digit == 0
    require(
        np.all(
            (x[right] > 170)
            & (x[right] < 305)
            & (z[right] > 48)
            & (z[right] < 89)
            & (np.where(thumb, -y - 5, y + 5)[right] > 0)
        ),
        "No opposing grip on the long handle",
    )
    # The helper spans the restored arc opposite the handle, beyond the
    # repair chord at x = -83 mm. Test in the moving skillet frame.
    require(
        np.all((radius[~right] > 121) & (radius[~right] < 136) & (x[~right] < -100)),
        "Left hand off repaired skillet wall",
    )
    outside = ~right & ~thumb
    require(np.all(radius[outside] > 129), "Support must be on exterior")
    # Count only the lower half of the 66 mm wall. Parts of a pad may
    # straddle the boundary. Exclude the thumb and every higher impulse.
    lower = outside & (z > 0) & (z <= 33)
    require(lower.any() and right.any() and anchors, "Missing grasp evidence")
    normal = np.zeros((len(pos), 5))
    up = np.zeros_like(normal)
    indices = (t[lower], digit[lower])
    np.add.at(normal, indices, a[lower, 7])
    np.add.at(up, indices, a[lower, 8])
    patch = np.asarray(anchors)
    k, d = patch[:, :2].astype(int).T
    h = np.einsum("ni,ni->n", (patch[:, 2:5] - DESK) * 1000 - pos[k, 0], rot[k, 0, :, 2])
    valid = (h > 0) & (h <= 33)
    np.add.at(up, (k[valid], d[valid]), patch[valid, 5])
    require(np.all(z[~right & thumb] > 38), "Missing opposition above support fingers")
    return (
        normal,
        up,
        {
            "lower_contact_height_mm": [float(z[lower].min()), float(z[lower].max())],
            "handle_contact_x_mm": [float(x[right].min()), float(x[right].max())],
        },
    )


def contact_history(contacts, friction, names, links, pos, rot):
    """Recover the load on the skillet, including tangential patch impulses.

    PhysX reports the normal toward actor 0. Its friction anchors are per
    header, not per normal contact. Sum each anchor only once.
    """
    n = len(pos)
    robot = set(names)
    actors = robot.union(BODIES, {"desk"})
    digits = {
        f"{side}_{digit}_DIP_Link": (i, d)
        for i, side in enumerate(SIDES)
        for d, digit in enumerate(DIGITS)
    }
    slots = {name: names.index(name) for name in digits}
    loads = np.zeros((n, 2, 5))
    vertical = np.zeros_like(loads)
    touch = np.zeros((n, 2), bool)
    desk, target, fruit, stone = np.zeros((4, n))
    pairs = defaultdict(float)
    grips = []
    anchors = []
    base_points = []
    for step, a, b, kind, force, depth, x, y, z, nx, ny, nz, ca, cb in contacts:
        require(
            1 <= step <= n
            and step == int(step)
            and a in actors
            and b in actors
            and a != b
            and kind in ("soft", "rigid")
            and force >= 0
            and all(map(isfinite, (force, depth, x, y, z, nx, ny, nz)))
            and abs(nx * nx + ny * ny + nz * nz - 1) < 1e-4,
            "Invalid PhysX contact",
        )
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        t = int(step) - 1
        if b in robot or (b == "skillet" and a not in robot):
            a, b, ca, cb, nz = b, a, cb, ca, -nz
        if a in robot:
            if b in robot or b == "desk":
                continue  # verify_motion checks these, including arm contacts.
            require(b == "skillet" and a in digits, "Unexpected robot contact with " + b)
            hand, digit = digits[a]
            require(cb.startswith("handle_" if hand else ("wall_", "heel_")), "Wrong grasp surface")
            touch[t, hand] = True
            loads[t, hand, digit] += force
            vertical[t, hand, digit] -= force * nz
            grips.append((t, hand, digit, slots[a], x, y, z, force, -force * nz))
        else:
            require(kind == "rigid", "Unexpected compliant object")
            if a == "skillet":
                if b == "lemon":
                    require(ca == "floor_000", "Lemon left cooking surface")
                    fruit[t] += force
                else:
                    require(
                        b in ("desk", "coaster") and ca.startswith(("floor_", "heel_")),
                        "Unexpected skillet support",
                    )
                    base_points.append((t, x, y, z))
                    (desk if b == "desk" else target)[t] += force * nz
            else:
                require({a, b} == {"desk", "coaster"}, "Lemon touched table or coaster")
                stone[t] += force
    for step, a, b, kind, x, y, z, ix, iy, iz, ca, cb in friction:
        require(
            1 <= step <= n
            and step == int(step)
            and all(map(isfinite, (x, y, z, ix, iy, iz)))
            and kind in ("soft", "rigid"),
            "Invalid friction anchor",
        )
        if a == "skillet":
            a, b, cb, iz = b, a, ca, -iz
        require(a in digits and b == "skillet", "Unexpected friction pair")
        hand, digit = digits[a]
        require(cb.startswith("handle_" if hand else ("wall_", "heel_")), "Wrong friction surface")
        vertical[int(step) - 1, hand, digit] -= HZ * iz
        if hand == 0 and digit > 0:
            anchors.append((int(step) - 1, digit, x, y, z, -HZ * iz))

    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(elbow, pairs, robot)
    lower, lower_up, metrics = check_grips(grips, anchors, pos, rot, links)
    safety.update(metrics)
    require(base_points, "No skillet support")
    points = np.asarray(base_points)
    t = points[:, 0].astype(int)
    bottom = np.einsum("ni,ni->n", (points[:, 1:] - DESK) * 1000 - pos[t, 0], rot[t, 0, :, 2])
    require(np.max(np.abs(bottom)) < 1.0, "Table contact off the bottom")
    safety.update(robot_lemon_contacts=0, lemon_table_contacts=0)
    return safety, loads, vertical, touch, lower, lower_up, desk, target, fruit, stone


def balance(pos, rot):
    relative = np.einsum("ni,nij->nj", pos[:, 1] - pos[:, 0], rot[:, 0])
    radius = np.linalg.norm(relative[:, :2], axis=1)
    tilt = np.degrees(np.arccos(np.clip(rot[:, 0, 2, 2], -1, 1)))
    require(tilt.max() <= 3.0, "Skillet tilt exceeded three degrees")
    require(radius.max() <= RADIUS / 2, "Lemon left the central half-radius")
    require(np.all((relative[:, 2] > 25) & (relative[:, 2] < 36)), "Lemon off skillet floor")
    return {
        "max_tilt_deg": float(tilt.max()),
        "inner_radius_mm": RADIUS,
        "max_offset_mm": float(radius.max()),
        "final_offset_mm": float(radius[-1]),
    }


def carry(pos, rot, loads, vertical, touch, lower, lower_up, desk, target, fruit, stone):
    """Find the flight from worktop support, independently of the controller."""
    low = lowest(pos, rot)
    raised = np.flatnonzero(low >= HEIGHT)
    require(len(raised) > 0, "Missing lift")
    first, last = raised[[0, -1]]
    start = np.flatnonzero(desk > 0)
    end = np.flatnonzero(target > 0)
    require(len(start) > 0 and len(end) > 0, "Missing worktop support")
    lift = int(start[-1] + 1)
    land = int(end[0])
    require(
        HZ // 2 < lift <= first < last < land < len(pos) - REST and desk[: HZ // 2].mean() > 4,
        "Skillet must lift from desk and land on coaster",
    )
    air = slice(lift, land)
    require((low[first : last + 1] >= HEIGHT).all(), "Skillet dipped during transfer")
    xy = pos[:, 0, :2]
    travel = float(np.linalg.norm(xy[last] - xy[first]))
    final = float(np.linalg.norm(xy[-1] - xy[0]))
    require(min(travel, final) >= 200, "Need 200 mm of raised horizontal travel")
    live = loads[air] > 0.005
    require(live.all(), "Lost multi-finger support")
    up = vertical[air].sum(2)
    exterior = np.maximum(lower_up[air], 0).sum(1)
    supporting = (lower[air] > 0.005).sum(1)
    require(np.all(supporting >= 3), "Need three fingers on lower exterior")
    require(
        (up > 0.1).all() and np.all(exterior > 0.1) and lower_up[air].sum(1).mean() > 0.1,
        "Lost upward load on skillet",
    )
    require(np.all(fruit[air] > 0), "Lost lemon support during transfer")
    require(touch[land].all() and (loads[land].sum(1) > 0).all(), "Released before bottom support")
    # A brief first impact can rebound. Keep load on both grips until
    # support becomes continuous and the coaster bears at least 1 N.
    seated = int(np.flatnonzero(target <= 0)[-1] + 1)
    loaded = np.flatnonzero(target[seated:] > 1.0)
    require(
        len(loaded) > 0 and (loads[land : seated + loaded[0] + 1].sum(2) > 0).all(),
        "Hands left before coaster took load",
    )
    release = np.flatnonzero(touch.any(1))[-1] + 1
    tail = slice(-REST - 1, None)
    require(
        release < len(pos) - REST
        and (target[tail] > 0).all()
        and (fruit[tail] > 0).all()
        and (stone[tail] > 0).all(),
        "Need two seconds of free support",
    )
    require(abs(target[tail].mean() - 9.81 * sum(MASSES[:2])) < 0.15, "Coaster not bearing weight")
    finish = float(np.linalg.norm(xy[-1] - pos[-1, 2, :2]))
    require(finish < 25, "Missed coaster centre")
    drift = [excursion(pos[tail], rot[tail], i) for i in range(3)]
    require(max(drift) <= RIGID_MM, "Unsettled objects")
    return {
        "lift_step": lift + 1,
        "land_step": land + 1,
        "release_step": int(release + 1),
        "supported_steps": land - lift,
        "seated_step": seated + 1,
        "max_clearance_mm": float(low.max()),
        "travel_mm": travel,
        "final_displacement_mm": final,
        "coaster_offset_mm": finish,
        "min_fingers": live.sum(2).min(0).tolist(),
        "min_upward_N": up.min(0).tolist(),
        "mean_upward_N": up.mean(0).tolist(),
        "min_lower_fingers": int(supporting.min()),
        "min_lower_positive_N": float(exterior.min()),
        "mean_lower_net_N": float(lower_up[air].sum(1).mean()),
        "coaster_load_N": float(target[tail].mean()),
        "settled_s": REST / HZ,
        "settled_motion_mm": drift,
    }


def verify(*, poses, links, names, contacts, friction, masses, materials, plan_ticks, steps):
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    require(
        steps == plan_ticks * SUBSTEPS
        and steps >= 4 * HZ
        and len(names) == 66
        and set(names) == reporting_names(),
        "Incomplete 480 Hz evidence",
    )
    for arr, count in ((poses, 3), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid pose sample",
        )
    require(np.shape(masses) == (3,) and np.allclose(masses, MASSES), "Unexpected masses")
    for actual, expected in zip(
        materials, ([FLOOR] + [GRIP] * 85, [FRUIT] * 6, [STONE]), strict=True
    ):
        require(
            np.shape(actual) == np.shape(expected)
            and np.allclose(sorted(map(tuple, actual)), sorted(expected)),
            "Unexpected sectors, friction or restitution",
        )
    pos = (poses[:, :, :3] - DESK) * 1000
    rot = Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(steps, 3, 3, 3)
    initial = Rotation.from_euler("z", [START_YAW, 0, 0], degrees=True).as_matrix()
    require(
        np.allclose(pos[0], START, atol=0.5)
        and np.allclose(rot[0], initial, atol=0.01)
        and np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 1.5
        and np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)).max() < 0.04,
        "Wrong initial positions or discontinuous motion",
    )
    names = list(names)
    safety, loads, vertical, touch, *support = contact_history(
        contacts, friction, names, links, pos, rot
    )
    report = carry(pos, rot, loads, vertical, touch, *support)
    posture = {}
    tail = slice(-REST - 1, None)
    for i, side in enumerate(SIDES):
        palm = links[:, names.index(side + "_hand_base_link")]
        posture[side] = verify_hand_posture(palm[:, 3:], side)
        if side == "right":
            axis = rot[:, 0] @ Rotation.from_euler("z", YAW, degrees=True).apply([-1.0, 0.0, 0.0])
            posture["handle"] = verify_hand_posture(
                palm[:, 3:],
                side,
                touch[:, i],
                tool_axes=axis,
                min_down=0.7,
                min_web_cos=0.8,
                max_pitch_deg=3,
            )
        require(
            np.linalg.norm(palm[tail, :3] - palm[0, :3], axis=1).max() < 0.005,
            "Hand did not withdraw",
        )
    require(
        np.linalg.norm(links[tail, :, :3] - links[-1, :, :3], axis=2).max() < 0.001,
        "Arms moving during final hold",
    )
    return {"safety": safety, "skillet": report, "lemon": balance(pos, rot), "posture": posture}


def verify_mt(samples, regions, result, ticks):
    """Check both hands at every 60 Hz display pose between lift and landing."""
    require(
        len(samples) == ticks
        and all(
            row["tick"] == t and row["step"] == t * SUBSTEPS and 0 <= row["matrix_error"] < 2e-6
            for t, row in enumerate(samples, 1)
        ),
        "MT and Viewer out of sync",
    )
    report = {"max_matrix_error": max(s["matrix_error"] for s in samples), "lag_ticks": 0}
    steps = np.arange(1, ticks + 1) * SUBSTEPS
    for side in SIDES:
        require(
            all(s[side]["targets"] == ["/World/Objects/skillet"] for s in samples),
            "Wrong MT target",
        )
        depth = np.array([s[side]["depth_mm"] for s in samples])
        channels = np.array([s[side]["pressure"] for s in samples])
        labels = np.asarray(regions[side])
        require(
            depth.shape == (ticks, 5)
            and channels.shape == (ticks, 451)
            and labels.shape == (451,)
            and np.isfinite(depth).all()
            and np.isfinite(channels).all()
            and np.all(depth >= 0)
            and np.all(channels >= 0),
            "Invalid MT observations",
        )
        tips = []
        for finger in DIGITS:
            mask = labels == finger + "_tip"
            require(mask.any(), "Missing tip taxels")
            tips.append(channels[:, mask].max(1))
        pressure = np.column_stack(tips)
        active = (depth > 0.15) & (pressure > 0)
        held = (steps >= result["skillet"]["lift_step"]) & (steps < result["skillet"]["land_step"])
        require(
            all(s["read_at"][side] == s["tick"] for s, on in zip(samples, held, strict=True) if on),
            "Stale MT observation on " + side,
        )
        require(held.any() and (active[held].sum(1) >= 3).all(), "Lost three-finger MT on " + side)
        tail = slice(-(REST // SUBSTEPS + 1), None)
        require(
            not depth[tail].any() and not pressure[tail].any(),
            "MT still active after withdrawal",
        )
        report[side] = {
            "peak_depth_mm": depth.max(0).tolist(),
            "peak_pressure": pressure.max(0).tolist(),
            "min_depth_mm_in_air": depth[held].min(0).tolist(),
            "min_pressure_in_air": pressure[held].min(0).tolist(),
            "grip_ticks": (np.flatnonzero(held)[[0, -1]] + 1).tolist(),
            "min_fingers": int(active[held].sum(1).min()),
        }
    return report
