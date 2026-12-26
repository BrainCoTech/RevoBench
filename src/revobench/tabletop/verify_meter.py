"""Physical measurements for metering three dice from a tumbler."""

from collections import defaultdict
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import require, verify_hand_posture, verify_motion

TASK = "proposal_71_meter_dice_cup"
MODELS = Path(__file__).parents[1] / "models"
DICE = ("one", "two", "three")
BODIES = ("measure", *DICE, "plate")
DIGITS = ("thumb", "index", "middle", "ring", "little")
SIDES = ("left", "right")
MASSES = (0.038, 0.012, 0.012, 0.012, 0.38)
FRICTION = ((0.42, 0.32), (0.38, 0.30), (0.38, 0.30), (0.38, 0.30), (0.55, 0.45))
HZ = 480
SUBSTEPS = 8
TABLE = 822.5
SIZE = 24.5
RIM = 91.5
FLOOR = 11.8
START = np.array(
    [
        [-95, 480, 0.15],
        [275, 555, SIZE / 2 + 0.15],
        [275, 465, SIZE / 2 + 0.15],
        [275, 375, SIZE / 2 + 0.15],
        [92, 490, 0.15],
    ]
)


REST = 2 * HZ


@lru_cache
def expected_links():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        link.GetName()
        for link in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if link.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def norm(v):
    return np.linalg.norm(v, axis=-1)


def angle(cosine):
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def rotation(xyzw):
    return (
        Rotation.from_quat(xyzw.reshape(-1, 4))
        .as_matrix()
        .reshape(*xyzw.shape[:-1], 3, 3)
    )


def contacts_by_body(contacts, names, steps):
    """Separate support, grip and hard overlaps, preserving every reported pair."""
    robot = set(names)
    depth = defaultdict(float)
    force = np.zeros((steps, 4, 5))
    hand = np.zeros((steps, 4), bool)
    table = np.zeros((steps, 5))
    base = np.zeros((steps, 3))
    plate = np.zeros((steps, 3))
    inside = np.zeros((steps, 3))
    adjacent = np.zeros((steps, 3, 3))
    pads = {f"{s}_{d}_DIP_Link": (s, j) for s in SIDES for j, d in enumerate(DIGITS)}
    for step, a, b, kind, load, mm, ca, cb, x, y, z, nx, ny, nz in contacts:
        require(
            1 <= step <= steps
            and 0 <= load < np.inf
            and -np.inf < mm < np.inf
            and abs(nx * nx + ny * ny + nz * nz - 1) < 0.001
            and np.isfinite(x + y + z),
            "Invalid contact sample",
        )
        t = step - 1
        depth[a, b, kind] = max(depth[a, b, kind], mm)
        if a in robot or b in robot:
            link, name = (a, b) if a in robot else (b, a)
            require(link in pads and name in BODIES[:4], "Unexpected robot contact")
            side, j = pads[link]
            i = BODIES.index(name)
            require(side == SIDES[int(i > 0)], "Wrong hand or target")
            hand[t, i] = True
            if kind == "soft":
                force[t, i, j] += load
            continue
        require(a != b and kind == "rigid", "Invalid rigid pair")
        if "desk" in (a, b):
            obj = a if b == "desk" else b
            table[t, BODIES.index(obj)] += load * abs(nz)
        elif "plate" in (a, b):
            die = a if b == "plate" else b
            require(die in DICE, "Cup struck the plate")
            plate[t, DICE.index(die)] += load * abs(nz)
        elif "measure" in (a, b):
            die, part = (a, cb) if b == "measure" else (b, ca)
            i = DICE.index(die)
            inside[t, i] += load
            if part == "base":
                base[t, i] += load * abs(nz)
        else:
            i, j = DICE.index(a), DICE.index(b)
            adjacent[t, i, j] += load
            adjacent[t, j, i] += load
    return depth, hand, force, table, base, inside, adjacent, plate


def supported(base, inside, adjacent):
    """A stack must carry load down to the actual cup floor."""
    connected = base.mean(0) > 0.01
    pairs = adjacent.mean(0) > 0.005
    for _ in range(2):
        connected |= pairs[connected].any(0)
    require(
        connected.all() and np.all(inside.mean(0) + adjacent.mean((0, 1)) > 0.01),
        "Missing die or no support path to cup floor",
    )


def metering(events, tilt, wrist):
    """Audit the physical rim crossings, then a sustained recovery of both axes."""
    ordered = sorted(events)
    require(len(ordered) == 3, "Need exactly three exits")
    gaps, pauses = [], []
    for a, b in pairwise(ordered):
        require(b - a >= 0.3 * HZ, "Multiple dice or exits less than 0.3 s apart")
        gaps.append((b - a) / HZ)
        low = (tilt[a:b] < min(tilt[a], tilt[b]) - 7) & (
            wrist[a:b] < min(wrist[a], wrist[b]) - 7
        )
        # The cup and hand must stay back together. A momentary dip does not count.
        edges = np.flatnonzero(np.diff(np.r_[False, low, False]))
        longest = (edges[1::2] - edges[::2]).max(initial=0)
        require(longest >= 0.4 * HZ, "Missing wrist recovery and pause")
        pauses.append(float(longest / HZ))
    return gaps, pauses


def grasp_ticks(force, first, last):
    """Whole 60 Hz control intervals in the measured lift and carry."""
    loads = force.reshape(-1, SUBSTEPS, 5).mean(1)
    start, stop = first // SUBSTEPS, last // SUBSTEPS
    pads = loads[start : stop + 1] > 0.005
    require(
        stop > start and pads[:, 0].all() and np.all(pads.sum(1) >= 3),
        "Lost thumb or opposing fingertip support",
    )
    return [int(start + 1), int(stop + 1)]


def check_rest(pos, rot, links, names, hand, table, plate):
    # Include both endpoints of a full two-second interval.
    tail = slice(-REST - 1, None)
    require(len(pos) > REST and not hand[tail].any(), "Not released for two seconds")
    require(
        (
            table[tail, 0].mean() > 0.25
            and table[tail, 4].mean() > 3
            and np.all(plate[tail].mean(0) > 0.08)
        ),
        "Missing final support",
    )
    require(
        np.all(angle(rot[tail, 0, 2, 2]) < 2)
        and np.max(abs(pos[tail, 0, 2])) < 0.6
        and np.max(norm(pos[tail, 0, :2] - START[0, :2])) < 20,
        "Cup not upright on table",
    )
    relative = (pos[tail, 1:4] - pos[tail, 4:5]) @ rot[tail, 4]
    radius = norm(relative[:, :, :2]).max(0)
    require(
        np.all(radius < 75)
        and np.all((relative[:, :, 2] > 12) & (relative[:, :, 2] < 18)),
        "Dice not resting in plate well",
    )
    # Bound every surface point's motion by translation plus the swept chord.
    delta = rot[tail] @ rot[-1].swapaxes(-1, -2)
    chord = np.sqrt(np.maximum(0, 3 - np.trace(delta, axis1=-2, axis2=-1)))
    drift = (norm(pos[tail] - pos[-1]) + chord * [99, 22, 22, 22, 135]).max(0)
    require(drift.max() < 0.5, "Objects not still for two seconds")
    require(
        norm(links[tail, :, :3] - links[-1, :, :3]).max() < 0.001, "Arms still moving"
    )
    for side in SIDES:
        palm = links[tail, names.index(side + "_hand_base_link"), :3] * 1000 - [
            0,
            0,
            TABLE,
        ]
        require(norm(palm[:, None] - pos[tail]).min() > 250, "Arms not withdrawn")
    return {
        "rest_s": REST / HZ,
        "max_drift_mm": drift.tolist(),
        "plate_radii_mm": radius.tolist(),
    }


def verify(*, poses, links, names, contacts, masses, materials, plan_ticks, steps):
    """Use measured motion, never command labels, to locate pickups and exits."""
    require(
        steps == plan_ticks * SUBSTEPS and steps >= 4 * HZ, "Incomplete 480 Hz trace"
    )
    require(len(names) == 66 and set(names) == expected_links(), "Missing link reports")
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    for a, count in ((poses, len(BODIES)), (links, len(names))):
        require(
            a.shape == (steps, count, 7)
            and np.isfinite(a).all()
            and np.allclose(norm(a[:, :, 3:]), 1, atol=1e-5),
            "Invalid poses",
        )
    require(
        np.allclose(masses, MASSES) and len(materials) == len(BODIES), "Invalid bodies"
    )
    for actual, expected in zip(materials, FRICTION, strict=True):
        require(
            np.shape(actual) == (1, 3) and np.allclose(actual, [[*expected, 0]]),
            "Unexpected friction or restitution",
        )
    pos = poses[:, :, :3] * 1000 - [0, 0, TABLE]
    rot = rotation(poses[:, :, 3:])
    require(
        norm(pos[0] - START).max() < 1.5 and norm(pos[:, 4] - START[4]).max() < 2,
        "Incorrect start or displaced plate",
    )
    require(norm(np.diff(pos, axis=0)).max() < 5, "Discontinuous motion")
    pairs, hand, force, table, base, inside, adjacent, plate = contacts_by_body(
        contacts, names, steps
    )
    elbows = [names.index("Link4_" + s) for s in "LR"]
    safety = verify_motion(links[:, elbows, 2].max(), pairs, set(names))
    palms = [links[:, names.index(s + "_hand_base_link"), 3:] for s in SIDES]
    axis = rot[:, 0, :, 2]
    posture = {s: verify_hand_posture(p, s) for s, p in zip(SIDES, palms, strict=True)}
    posture["grasp"] = verify_hand_posture(palms[0], "left", hand[:, 0], tool_axes=axis)
    tilt = angle(axis[:, 2])
    wrist = angle(-rotation(palms[0])[:, 2, 1])
    local = (pos[:, 1:4] - pos[:, :1]) @ rot[:, 0]
    radial = norm(local[:, :, :2])
    mouth = pos[:, 0] + RIM * axis
    over = norm(mouth[:, :2] - pos[:, 4, :2])
    holding = np.flatnonzero(hand[:, 0])
    lifted = np.flatnonzero(pos[:, 0, 2] > 6)
    require(
        len(holding) and len(lifted) and np.all(np.diff(lifted) == 1),
        "Missing cup lift",
    )
    grasp, lift, lower = holding[0], lifted[0], lifted[-1]
    require(
        HZ < grasp < lift < lower < holding[-1] < steps - REST, "Cup handling sequence"
    )
    require(
        tilt[:lift].max() < 4 and norm(pos[:lift, 0, :2] - START[0, :2]).max() < 5,
        "Cup moved before loading",
    )
    require(not hand[grasp:, 1:].any(), "Finger touched dice during pour")
    span = slice(grasp, holding[-1] + 1)
    clearance = finger_clearance(links[span], names, pos[span, 0], rot[span, 0])
    support = slice(grasp - HZ // 4, grasp)
    supported(base[support], inside[support], adjacent[support])
    require(table[support, 0].mean() > 0.6, "Cup not supported during loading")
    require(
        np.all(radial[support] < 15)
        and np.all(
            (local[support, :, 2] > FLOOR + 9) & (local[support, :, 2] < RIM - 15)
        ),
        "Not all three dice inside cup",
    )
    carry = np.flatnonzero((pos[:, 0, 2] > 50) & (over < 115) & (tilt < 10))
    require(
        len(carry) and carry[0] < np.argmax(tilt > 30),
        "Move mouth over plate before tipping",
    )
    windows, entries, exits = {}, [], []
    windows["measure"] = grasp_ticks(force[:, 0], lift, lower)
    for i, name in enumerate(DICE):
        touch = np.flatnonzero(hand[:, i + 1])
        require(
            len(touch) and touch[0] > HZ // 4 and touch[-1] < grasp, "Missing pickup"
        )
        require(not entries or touch[0] > entries[-1], "Load one die at a time")
        require(table[: touch[0], i + 1].mean() > 0.08, "Die not on desk")
        height = local[:, i, 2]
        mouth_zone = radial[:, i] < 18
        crossings = (
            np.flatnonzero((height[1:] < RIM) & (height[:-1] >= RIM) & mouth_zone[1:])
            + 1
        )
        entry = crossings[crossings < grasp]
        require(
            len(entry) == 1 and touch[-1] < entry[0] < grasp - HZ // 4,
            "Missing clean entry",
        )
        entries.append(int(entry[0]))
        held = np.flatnonzero((pos[:, i + 1, 2] > 18) & (force[:, i + 1].sum(1) > 0.8))
        require(
            len(held)
            and held[-1] - held[0] >= HZ // 2
            and height[held[-1]] > RIM
            and mouth_zone[held[-1]]
            and not table[held[0] :, i + 1].any(),
            "Missing die carry",
        )
        windows[name] = grasp_ticks(force[:, i + 1], held[0], held[-1])
        land = np.flatnonzero(plate[:, i] > 0.001)
        require(len(land) and lift < land[0] < lower, "Missing plate landing")
        leaving = np.flatnonzero(height[lift : land[0] + 1] >= RIM)
        require(len(leaving), "Die did not leave cup")
        out = lift + leaving[0]
        require(
            out > carry[0]
            and over[out] < 80
            and tilt[out] > 85
            and mouth_zone[out]
            and height[out : land[0] + 1].min() >= RIM,
            "Exit did not cross mouth above plate",
        )
        require(
            radial[entry[0] : out, i].max() < 18
            and height[entry[0] : out].min() > FLOOR + 8,
            "Die escaped through cup wall or floor",
        )
        require(
            norm(pos[land[0] :, i + 1, :2] - pos[land[0] :, 4, :2]).max() < 111,
            "Die escaped plate",
        )
        exits.append(int(out))
    gaps, pauses = metering(exits, tilt, wrist)
    rest = check_rest(pos, rot, links, names, hand, table, plate)
    return dict(
        safety=safety,
        posture=posture,
        grip_ticks=windows,
        **rest,
        entry_steps=[i + 1 for i in entries],
        exit_steps=[i + 1 for i in exits],
        exit_order=[DICE[i] for i in np.argsort(exits)],
        gap_s=gaps,
        recovery_s=pauses,
        exit_tilt_deg=tilt[sorted(exits)].tolist(),
        lift_step=int(lift + 1),
        cup_floor_N=float(base[support].sum(1).mean()),
        pour_hand_die_contacts=0,
        finger_clearance_mm=clearance,
    )


def verify_mt(samples, regions, result, ticks):
    """Pair optical depth and tip pressure on each measured 60 Hz carry frame."""
    require(
        len(samples) == ticks
        and all(
            row["tick"] == i
            and row["step"] == SUBSTEPS * i
            and 0 <= row["matrix_error"] < 2e-6
            and 0 <= row["surface_error_mm"] < 0.001
            for i, row in enumerate(samples, 1)
        ),
        "MT, viewport and solver out of sync",
    )
    metrics = {}
    for side, names in zip(SIDES, (("measure",), DICE), strict=True):
        targets = ["/World/Objects/" + key for key in names]
        require(
            all(row[side]["targets"] == targets for row in samples),
            "Incorrect MT target",
        )
        depth = np.array([row[side]["depth_mm"] for row in samples])
        pressure = np.array([row[side]["pressure"] for row in samples])
        require(
            depth.shape == (ticks, 5)
            and pressure.shape == (ticks, 451)
            and np.isfinite(depth).all()
            and np.isfinite(pressure).all()
            and np.all(depth >= 0)
            and np.all(pressure >= 0),
            "Invalid MT data",
        )
        labels = np.asarray(regions[side])
        tips = []
        for finger in DIGITS:
            mask = labels == finger + "_tip"
            require(mask.shape == (451,) and mask.any(), "Missing MT tip channels")
            tips.append(pressure[:, mask].max(1))
        tip = np.column_stack(tips)
        for name in names:
            first, last = result["grip_ticks"][name]
            require(1 <= first < last <= ticks, "Invalid grip window")
            held = slice(first - 1, last)
            active = (depth[held] > 0.15) & (tip[held] > 0)
            require(
                active[:, 0].all() and np.all(active.sum(1) >= 3),
                f"Lost multi-finger MT contact on {name}",
            )
            metrics[name] = {
                "min_digits": int(active.sum(1).min()),
                "min_depth_mm": depth[held].min(0).tolist(),
                "min_pressure": tip[held].min(0).tolist(),
                "max_depth_mm": depth[held].max(0).tolist(),
            }
        require(
            not depth[-1].any() and not pressure[-1].any(), "MT active after withdrawal"
        )
    return {
        "grips": metrics,
        "max_matrix_error": max(row["matrix_error"] for row in samples),
        "max_surface_error_mm": max(row["surface_error_mm"] for row in samples),
        "frame_offset": 0,
    }


@lru_cache
def tip_geometry():
    """Read both the hard fingertip shells and the compliant pad meshes in DIP frames."""
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    cache = UsdGeom.XformCache()
    pieces = []
    for side in SIDES:
        for digit in DIGITS:
            link = f"{side}_{digit}_DIP_Link"
            base = stage.GetPrimAtPath("/revotron_bimanual/" + link)
            inv = cache.GetLocalToWorldTransform(base).GetInverse()
            for part in Usd.PrimRange(base):
                if part.IsA(UsdGeom.Mesh):
                    m = np.asarray(cache.GetLocalToWorldTransform(part) * inv)
                    points = (
                        np.asarray(part.GetAttribute("points").Get()) @ m[:3, :3]
                        + m[3, :3]
                    )
                    pieces.append(
                        (
                            link,
                            "_rubber_link/" in str(part.GetPath()),
                            1000 * points[ConvexHull(points).vertices],
                        )
                    )
    require(len(pieces) == 20, "Incomplete fingertip geometry")
    return pieces


def finger_clearance(links, names, cup, axes):
    """Separate the convex fingertip shells from the bore with a radial plane.

    Test the entire rigid shell. For the compressible silicone, test the open
    lip where a finger could reach in, allowing pad compression on the barrel.
    """
    minimum = np.inf
    for link, rubber, mesh in tip_geometry():
        pose = links[:, names.index(link)]
        offset = pose[:, :3] * 1000 - [0, 0, TABLE] - cup
        near = np.flatnonzero(norm(offset) < RIM + norm(mesh).max() + 30)
        for chunk in range(0, len(near), 128):
            i = near[chunk : chunk + 128]
            local = (
                mesh @ rotation(pose[i, 3:]).transpose(0, 2, 1) + offset[i, None]
            ) @ axes[i]
            if rubber:
                local = local[local[:, :, 2].max(1) >= RIM - 5]
            if not len(local):
                continue
            xy = local[:, :, :2]
            # Closest vertex chooses a direction. The minimum projection is
            # a lower bound on the radius of every point of the convex hull.
            direction = xy[np.arange(len(xy)), norm(xy).argmin(1)]
            direction /= np.maximum(norm(direction)[:, None], 1e-9)
            minimum = min(minimum, np.einsum("nij,nj->ni", xy, direction).min())
    require(minimum > 26.6, "Finger reached into the cup")
    return float(minimum - 26.6)
