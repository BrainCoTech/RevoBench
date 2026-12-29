"""Recheck a cow hitch from 480 Hz transforms and PhysX contact impulses."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from .safety import require, verify_hand_posture, verify_motion
from .tie_cow_hitch_geometry import (
    HALF,
    PITCH,
    N,
    axes,
    centreline,
    check_geometry,
    check_lock,
    check_threading,
    norm,
)

TASK = "tie_cow_hitch"
MODELS = Path(__file__).parents[1] / "models"
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
BODIES = tuple(f"cord_{i:02d}" for i in range(N))
HZ = 480
SUBSTEPS = 8
TUG_STEPS = 7 * HZ
MIN_MT_MM = 0.15  # Same active-depth threshold as the utensil handover.
LABELS = (
    (119, "Reach for the folded rope"),
    (186, "Align with the bight and both tails"),
    (246, "Grasp"),
    (329, "Open bight and thread both ends"),
    (459, "Release the bight"),
    (604, "Reach under the offered tails"),
    (648, "Share the load"),
    (760, "Transfer to the left hand"),
    (1037, "Draw through the bight"),
    (1110, "Regrasp above the left hand"),
    (1180, "Tension both strands"),
    (1327, "Cinch"),
    (1480, "Reach around the knot"),
    (1563, "Support the two sides of the bight"),
    (1710, "Seat the bight against the bar"),
    (1772, "Release the loop while holding both ends"),
    (1885, "Release the tails"),
    (2075, "Withdraw"),
    (2272, "Check unloaded knot"),
)
# Inclusive 60 Hz tick numbers. Do not count the open reach, release or
# hand repositioning as a loaded grasp. Each transfer has a two-hand overlap.
GRASPS = (
    (0, 234, 329),
    (1, 234, 648),
    (0, 636, 1180),
    (1, 1120, 1772),
    (0, 1563, 1710),
)


@lru_cache
def expected_links():
    from pxr import Usd

    s = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in s.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0.0
    )


def array(data, key, shape):
    value = np.asarray(data[key])
    require(value.shape == shape and np.isfinite(value).all(), "Bad trace array " + key)
    return value


def check_tactile(ticks, depth_mm, pressure):
    """Run separately on raw, same-tick RevoSim MT readings in anatomical order."""
    ticks = np.asarray(ticks)
    require(
        ticks.ndim == 1 and np.array_equal(ticks, np.arange(1, LABELS[-1][0] + 1)),
        "Incomplete or shifted MT sampling",
    )
    depth = np.asarray(depth_mm)
    force = np.asarray(pressure)
    require(
        depth.shape == force.shape == (len(ticks), 2, 5)
        and np.isfinite(depth).all()
        and np.isfinite(force).all()
        and (force >= 0).all()
        and (depth >= 0).all()
        and (depth <= 4.0).all(),
        "Invalid MT samples",
    )
    require(not depth[-120:].any() and not force[-120:].any(), "MT is active after release")
    metrics = []
    for side, first, last in GRASPS:
        region = (slice(first - 1, last), side)
        live = (depth[region] > MIN_MT_MM) & (force[region] > 0)
        require(
            np.all(live.sum(axis=1) >= 3), "Fewer than three loaded MT fingers on " + SIDES[side]
        )
        metrics.append(
            {
                "hand": SIDES[side],
                "ticks": [first, last],
                "min_fingers": int(live.sum(axis=1).min()),
                "peak_mm": float(depth[region].max()),
                "peak_pressure": float(force[region].max()),
            }
        )
    return metrics


def verify_mt(data):
    """Check the full Viewer record, including its unmapped 451 pressure channels."""
    count = LABELS[-1][0]
    ticks = array(data, "ticks", (count,))
    steps = array(data, "steps", (count,))
    surface = array(data, "surface_mm", (count,))
    sync = array(data, "sync_mm", (count,))
    require(
        np.array_equal(steps, SUBSTEPS * ticks)
        and np.all((surface >= 0) & (surface < 0.001))
        and np.all((sync >= 0) & (sync < 0.001)),
        "MT surfaces or measurement steps out of sync",
    )
    channels = array(data, "channels", (count, 2, 451))
    masks = array(data, "tip_channels", (2, 5, 451))
    require(
        tuple(data["anatomical_digits"]) == DIGITS
        and masks.dtype == np.bool_
        and masks.any(axis=2).all()
        and (masks.sum(axis=1) <= 1).all()
        and (channels >= 0).all()
        and not channels[-120:].any(),
        "Invalid fingertip pressure mapping or residual pressure",
    )
    pressure = np.empty((count, 2, 5))
    for side, hand in enumerate(masks):
        for digit, taxels in enumerate(hand):
            pressure[:, side, digit] = channels[:, side, taxels].max(axis=1)
    require(np.array_equal(pressure, data["pressure"]), "Finger pressure and raw taxels differ")
    metrics = check_tactile(ticks, data["depth_mm"], pressure)
    markers = array(data, "marker", (count, 2, 5, 100, 3))
    slots = array(data, "backend_slots", (5,))
    require(
        slots.dtype.kind in "iu" and sorted(slots) == list(range(5)), "Invalid MT ordering"
    )
    motion = np.max(np.abs(markers[:, :, slots]), axis=(3, 4))
    for side, first, last in GRASPS:
        w = (slice(first - 1, last), side)
        live = (data["depth_mm"][w] > MIN_MT_MM) & (pressure[w] > 0) & (motion[w] > 0)
        require(np.all(live.sum(axis=1) >= 3), "Missing MT marker response")
    return metrics


def force_channels(rows, order, length):
    """Keep the two tails and the central bight separate throughout each handover."""
    require(
        rows.ndim == 2
        and rows.shape[1] == 9
        and len(rows) > 0
        and np.isfinite(rows).all()
        and np.array_equal(rows[:, :4], rows[:, :4].astype(np.int64)),
        "Missing or malformed PhysX contacts",
    )
    s, i, j, soft = rows[:, :4].astype(np.int64).T
    require(
        s.min() >= 1
        and s.max() <= length
        and np.all(np.diff(s) >= 0)
        and np.all(i >= 0)
        and np.all(i < j)
        and np.all(j < len(order))
        and np.isin(soft, [0, 1]).all()
        and (rows[:, 4:6] >= 0).all()
        and (rows[:, 4:6] > 0).any(axis=1).all(),
        "Invalid pair/contact history",
    )
    s = s - 1
    weights = rows[:, 5]
    robot = (j >= N) & (j < N + 66)
    cord = i < N
    digits = {
        f"{side}_{digit}_DIP_Link": (a, b)
        for a, side in enumerate(SIDES)
        for b, digit in enumerate(DIGITS)
    }
    # Identity is preserved by the fixed joint and body ordering. Never infer
    # which free end moved from its current position or its colour.
    load = np.zeros((length // SUBSTEPS, 2, 5, N))
    pair_depth = {}
    codes = (i * len(order) + j) * 2 + soft
    unique, inverse = np.unique(codes, return_inverse=True)
    maxima = np.zeros(len(unique))
    np.maximum.at(maxima, inverse, rows[:, 4])
    for code, peak in zip(unique, maxima, strict=True):
        a, b = divmod(code // 2, len(order))
        kind = "soft" if code % 2 else "rigid"
        pair_depth[order[a], order[b], kind] = peak
        if kind == "soft":
            require(
                order[a] in digits or order[b] in digits, "Unexpected soft collision classification"
            )
    for name, (side, digit) in digits.items():
        mask = cord & (soft == 1) & (j == order.index(name))
        np.add.at(load[:, side, digit], (s[mask] // SUBSTEPS, i[mask]), weights[mask] / SUBSTEPS)
    require(
        not (cord & ((j == len(order) - 1) | ((j < N) & (j - i < 2)))).any(),
        "Rope hit table or an unexpected neighbour",
    )

    def pressure(mask):
        return np.bincount(s[mask], weights=weights[mask], minlength=length)

    # Non-neighbour contact between each *running strand* and the transverse
    # part of the bight is the evidence for the friction lock.
    left = pressure((i < 18) & (j >= HALF - 4) & (j < HALF))
    right = pressure((i >= HALF) & (i < HALF + 4) & (j >= N - 18) & (j < N))
    rod = pressure(cord & (j == len(order) - 2))
    in_hand = cord & robot
    require(in_hand.any(), "No hand-rope contact")
    # Check all rigid surfaces too. During the first handover the left hand
    # must leave the bight before reaching back through the offered strands.
    for side, start, stop in (("left", 405, 580), ("right", 700, 1090), ("left", 1230, 1495)):
        hand = np.array([name.startswith(side + "_") for name in order])
        window = (s >= start * SUBSTEPS) & (s < stop * SUBSTEPS)
        require(not (in_hand & hand[j] & window).any(), "Unexpected hand support during transfer")
    return pair_depth, load, rod, np.stack([left, right], axis=1), int(s[in_hand].max() + 1)


def check_grasps(load, crossings):
    """Require bight support, actual dual-strand transfer and independent grips."""
    values = []
    for phase, (side, first, last) in enumerate(GRASPS):
        region = load[first - 1 : last, side]
        if phase == 0:
            pads = region[:, :, HALF - 5 : HALF + 5].sum(axis=2)
        else:
            if phase == 4:
                first_leg = region[:, :, HALF - 7 : HALF]
                second_leg = region[:, :, HALF : HALF + 7]
                message = "Both sides of the bight must be supported"
            else:
                first_leg, second_leg = region[:, :, :6], region[:, :, -6:]
                message = "Both rope tails must be loaded"
            a, b = first_leg.sum(axis=2), second_leg.sum(axis=2)
            require(np.all(a.sum(axis=1) > 0.001) and np.all(b.sum(axis=1) > 0.001), message)
            pads = a + b
        require(np.all((pads > 0.001).sum(axis=1) >= 3), "Missing three-finger pad support")
        values.append(float(pads.sum(axis=1).min()))
    require(
        all(246 * SUBSTEPS < k < 329 * SUBSTEPS for k in crossings),
        "Threading outside two-hand support",
    )
    require(
        not load[405:610, 0].any() and not load[700:1090, 1].any() and not load[1230:1495, 0].any(),
        "The bight was not released or the tails were not handed over",
    )
    return values


def check_feed(points):
    """Confirm the two tips and the supported loop moved past one another."""
    start, finish = points[np.array([246, 329]) * SUBSTEPS - 1]
    travel = finish[[0, -1], 1] - start[[0, -1], 1]
    require(
        (start[[0, -1], 1] < 0).all()
        and (finish[[0, -1], 1] > 0).all()
        and (travel > 3 * PITCH).all()
        and start[HALF, 1] - finish[HALF, 1] > 1.5 * PITCH
        and (finish[[0, -1], 2] > finish[HALF, 2]).all(),
        "Missing coordinated bight opening and tip feed",
    )
    return (travel * 1000).tolist()


def check_robot(links, depths, robot):
    """Audit every reported pose, including approaches and returns to home."""
    elbows = [robot.index("Link4_L"), robot.index("Link4_R")]
    safety = verify_motion(
        links[:, elbows, 2].max(), depths, frozenset(robot), worktops=("desk", "bar")
    )
    posture = {
        side: verify_hand_posture(links[:, robot.index(side + "_hand_base_link"), 3:], side)
        for side in SIDES
    }
    return {**safety, "posture": posture}


def friction_lock(bar, clamps, off):
    """Require support by the pole and compression of both strands after release."""
    require(0 < off < len(bar) and clamps.shape == (len(bar), 2), "Missing clamp samples")
    fraction = (clamps[off:] > 1.0e-4).mean(axis=0)
    require(fraction.min() > 0.95 and (bar[off:] > 0).all(), "Knot lost its friction contacts")
    return {
        "clamped_fraction": fraction.tolist(),
        "min_released_bar_load_N": float(bar[off:].min()),
    }


def verify(trace):
    """Check the measured run, including all unloaded samples after the last grip."""
    length = LABELS[-1][0] * SUBSTEPS
    require(
        trace["task"] == TASK
        and trace["ticks"] == length // SUBSTEPS
        and trace["rate_hz"] == HZ
        and np.array_equal(trace["steps"], np.arange(1, length + 1)),
        "Incomplete 480 Hz run",
    )
    names = tuple(trace["order"])
    require(
        len(names) == N + 68
        and names[:N] == BODIES
        and names[-2:] == ("bar", "desk")
        and frozenset(names[N:-2]) == expected_links()
        and len(expected_links()) == 66,
        "Missing or reordered bodies",
    )
    masses = array(trace, "masses_kg", (N,))
    require(np.allclose(masses, 0.065 * PITCH, rtol=1.0e-5), "Wrong rope mass")
    surfaces = array(trace, "materials", (N, 3, 3))
    require(np.allclose(surfaces, [0.70, 0.574, 0.0]), "Changed rope friction")
    materials = np.asarray(trace["hand_materials"])
    require(
        materials.shape == (2, 3)
        and np.allclose(materials, [[1.30, 1.15, -280.0], [1.30, 1.15, 0.0]]),
        "Incorrect hand friction or pad compliance",
    )
    targets = array(trace, "targets_rad", (length // SUBSTEPS, 2, 28))
    joints = array(trace, "joints_rad", (length, 2, 28))
    home = array(trace, "home_rad", (2, 28))
    require(
        np.allclose(targets[0], home, atol=1.0e-6)
        and np.allclose(targets[-120:], home, atol=1.0e-6)
        and np.max(abs(np.diff(targets, axis=0))) * 60 < 2,
        "Invalid 60 Hz command stream",
    )
    require(np.max(abs(joints[-1] - home)) < 0.05, "Arms did not return home")
    bodies = array(trace, "rope_poses", (length, N, 7))
    links = array(trace, "link_poses", (length, 66, 7))
    for poses in (links, bodies):
        require(
            np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1.0, atol=1.0e-5),
            "Invalid measured quaternion",
        )
    rows = np.asarray(trace["contacts"])
    depths, load, bar, clamps, off = force_channels(rows, names, length)
    require((bar[HZ // 2 :] > 0).all(), "Missing continuous support by the bar")
    safety = check_robot(links, depths, names[N:-2])
    a, b = axes(bodies)
    geometry = check_geometry(a, b)
    p = centreline(a, b)
    require(0 < off < length - 2 * HZ, "Missing unloaded hold")
    threading = check_threading(p, off)
    loads = check_grasps(load, threading["crossing_steps"])
    # The knot must already be seated when the last hand leaves. Self-weight
    # remains on both free ends while both arms move away and return home.
    lock = check_lock(p, off, HZ)
    friction = friction_lock(bar, clamps, off)
    return {
        **safety,
        **geometry,
        **threading,
        **lock,
        **friction,
        "steps": length,
        "last_finger_step": off,
        "released_seconds": (length - off) / HZ,
        "min_grip_N": loads,
        "feed_mm": check_feed(p),
    }


def tug_forces(bias=0.0):
    """World-frame test loads in N, only for a separate post-release experiment."""
    require(bias in (-0.055, 0.0, 0.055), "Unknown load balance")
    # Rest 0.5 s, ramp 0.25 s, hold 1 s, unload 0.25 s and relax 5 s.
    t = np.arange(1, TUG_STEPS + 1) / HZ
    u = np.clip(np.minimum((t - 0.5) / 0.25, (2.0 - t) / 0.25), 0.0, 1.0)
    forces = np.zeros((len(t), N, 3), np.float32)
    weight = np.array([0.18 + bias, 0.18 - bias])
    forces[:, [0, N - 1], 2] = (-(u**3) * (10.0 - 15.0 * u + 6.0 * u**2))[:, None] * weight
    return forces


def tug_response(bar, clamps, tip_z):
    """A force column alone is insufficient. Test both motion and normal impulses."""
    for values, shape in (
        (bar, (TUG_STEPS,)),
        (clamps, (TUG_STEPS, 2)),
        (tip_z, (TUG_STEPS, 2)),
    ):
        require(values.shape == shape and np.isfinite(values).all(), "Incomplete tug response")
    before = slice(0, HZ // 2)
    full = slice(3 * HZ // 4, 7 * HZ // 4)
    after = slice(-HZ, None)
    fraction = (clamps[full] > 1.0e-4).mean(axis=0).min()
    require(fraction > 0.95, "Unloaded strand during full tug")
    require(
        bar[full].mean() > 1.1 * bar[before].mean()
        and (clamps[full].mean(0) > 1.1 * clamps[before].mean(0)).all(),
        "No contact response to the applied pull",
    )
    # Both ends must descend under load and recoil by more than one contact
    # offset when released. This also rejects a frozen pose with edited impulses.
    loaded = tip_z[full].mean(axis=0)
    require(
        all((tip_z[window].mean(axis=0) - loaded > 0.00025).all() for window in (before, after)),
        "Missing tip travel or recoil under load",
    )
    return {
        "minimum_clamp_fraction_under_full_pull": float(fraction),
        "mean_normal_N": {
            name: {"bar": float(bar[sl].mean()), "clamps": clamps[sl].mean(0).tolist()}
            for name, sl in [("before", before), ("full_load", full), ("after", after)]
        },
    }


def verify_tug(trace, tug, bias=0.0):
    """Verify the continuation of a successful skill with both hands withdrawn."""
    forces = array(tug, "external_N", (TUG_STEPS, N, 3))
    require(np.array_equal(forces, tug_forces(bias)), "Wrong tug or force injected elsewhere")
    require(np.array_equal(tug["steps"], np.arange(1, TUG_STEPS + 1)), "Truncated pull")
    require(np.array_equal(tug["before"], trace["rope_poses"][-1]), "The knot was reset")
    primary = verify(trace)
    q = array(tug, "joints_rad", (TUG_STEPS, 2, 28))
    require(np.max(abs(q - trace["home_rad"])) < 0.05, "Arm moved during pull")
    links = array(tug, "link_poses", (TUG_STEPS, 66, 7))
    rope = array(tug, "rope_poses", (TUG_STEPS, N, 7))
    for poses in (links, rope):
        require(
            np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1.0, atol=1.0e-5),
            "Invalid measured quaternion",
        )
    # Include the boundary from the last task sample to the first load sample
    # in every geometric and topological test. Do not re-seed a tied rope.
    steps = len(trace["steps"])
    names = tuple(trace["order"])
    rows = np.asarray(tug["contacts"]).copy()
    require(rows.ndim == 2 and rows.shape[1] == 9 and len(rows), "Missing tug contacts")
    require((rows[:, 0] > 0).all(), "Invalid pull timestamp")
    rows[:, 0] += steps
    depths, _, bar, clamps, off = force_channels(
        np.concatenate((trace["contacts"], rows)), names, steps + TUG_STEPS
    )
    require(off == primary["last_finger_step"], "A finger touched the rope during the pull")
    safety = check_robot(links, depths, names[N:-2])
    a, b = axes(np.concatenate((trace["rope_poses"], rope)))
    geometry = check_geometry(a, b)
    p = centreline(a, b)
    topology = check_threading(p, off)
    lock = check_lock(p, off, HZ)
    friction = friction_lock(bar, clamps, off)
    response = tug_response(bar[steps:], clamps[steps:], p[steps:, [0, -1], 2])
    radii = norm(p[steps - 1 :, HALF, 1:]) * 1000
    movement = norm(p[-1] - p[steps - 1]) * 1000
    return {
        **geometry,
        **topology,
        **lock,
        **friction,
        **response,
        "safety": safety,
        "steps": TUG_STEPS,
        "applied_steps": int((forces[:, 0, 2] < 0).sum()),
        "direction": "vertical downward",
        "peak_per_tail_N": (-forces[:, [0, -1], 2].min(0)).tolist(),
        "before_mm": float(radii[0]),
        "after_mm": float(radii[-1]),
        "max_radius_during_test_mm": float(radii.max()),
        "end_to_end_tip_displacement_mm": movement[[0, -1]].tolist(),
    }
