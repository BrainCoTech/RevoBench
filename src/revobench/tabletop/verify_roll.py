"""Reconstruct the pass from 480 Hz measured body and hand poses, in millimetres."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_43_roll_and_catch"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("baseball", "tissues")
MASSES = (0.130, 0.250)
MATERIALS = ((0.80, 0.70, 0.0), (0.50, 0.40, 0.0))
DIGITS = ("thumb", "index", "middle", "ring", "little")
ORIGIN = np.array([0.0, 0.47, 0.8225])
RADIUS = 34.5
START = 165
ZONE = (-180, -115)
SPEED = (180, 900)
HZ = 480
SUBSTEPS = 8

SIDES = ("left", "right")


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def contacts_by_step(contacts, n, names, elbow):
    """Count every overlap for exclusion, but require pad force to credit a grasp."""
    pairs = defaultdict(float)
    touch = np.zeros((n, 2), bool)
    forces = np.zeros((n, 2, 5))
    desk = np.zeros(n)
    fingers = {
        f"{side}_{digit}_DIP_Link": (i, j)
        for i, side in enumerate(SIDES)
        for j, digit in enumerate(DIGITS)
    }
    for step, a, b, kind, force, depth in contacts:
        require(
            1 <= step <= n and np.isfinite([force, depth]).all() and force >= 0,
            "Invalid contact report",
        )
        key = a, b, kind
        pairs[key] = max(pairs[key], depth)
        if "tissues" in (a, b):
            require("desk" in (a, b), "Touched tissues")
        if "baseball" not in (a, b):
            continue
        other = b if a == "baseball" else a
        if other == "desk":
            desk[step - 1] += force
        else:
            require(other in fingers, "Unexpected baseball contact with " + other)
            hand, digit = fingers[other]
            touch[step - 1, hand] = True
            if kind == "soft":
                forces[step - 1, hand, digit] += force
    return touch, forces, desk, verify_motion(elbow, pairs, set(names))


def free_roll(pos, quat, velocity, desk):
    """Project incremental world rotations onto the rolling axis, excluding spin."""
    require(len(pos) >= 2, "No independent roll")
    travel = pos[0, 0] - pos[-1, 0]
    require(travel >= 150, "Free roll shorter than 150 mm")
    speed = np.linalg.norm(velocity[0, :2])
    require(SPEED[0] <= speed <= SPEED[1], "Release speed outside preset window")
    require(np.all(desk > 0) and np.all(abs(pos[:, 2] - RADIUS) < RIGID_MM), "Ball left desk")
    delta = np.diff(pos[:, :2], axis=0)
    require(np.all(delta[:, 0] < 0), "Ball reversed during free roll")
    rotations = Rotation.from_quat(quat)
    turn = (rotations[1:] * rotations[:-1].inv()).as_rotvec()
    rolled = RADIUS * np.column_stack((turn[:, 1], -turn[:, 0]))
    arc = -rolled[:, 0].sum()
    require(arc >= 0.85 * travel, "Sliding without true forward rotation")
    slip = np.linalg.norm(rolled - delta, axis=1) / np.linalg.norm(delta, axis=1)
    require(slip.max() <= 0.15 + 1e-6, "Slip during free roll")
    require(
        np.linalg.norm(delta * HZ - velocity[1:, :2], axis=1).max() < 4
        and np.linalg.norm(delta[0] * HZ - velocity[0, :2]) < 4
        and np.ptp(velocity[:, 0]) < 0.10 * speed,
        "Discontinuous or assisted free roll",
    )
    return {
        "free_mm": float(travel),
        "release_mm_s": float(speed),
        "rotation_rad": float(arc / RADIUS),
        "rolled_mm": float(arc),
        "rolling_ratio": float(arc / travel),
        "max_slip_fraction": float(slip.max()),
    }


def recovery(pos, velocity, touch, forces, desk, catch):
    """Require a distinct stop on the desk before the five-finger pickup."""
    require(
        ZONE[0] <= pos[catch, 0] <= ZONE[1] and abs(pos[catch, 1]) < 40,
        "Missed receiving zone",
    )
    overshoot = max(0.0, ZONE[0] - pos[:, 0].min())
    require(overshoot <= 50, "Overshoot beyond receiving zone")
    require(np.max(abs(pos[:, 1])) < 50, "Left the rolling lane")
    stop = slice(catch + HZ // 2, catch + HZ)
    speed = np.linalg.norm(velocity, axis=1)
    left = forces[:, 0]
    require(
        catch + HZ < len(pos)
        and (desk[catch : stop.stop] > 0).all()
        and np.all(np.abs(pos[catch : stop.stop, 2] - RADIUS) < RIGID_MM)
        and np.max(left[catch : catch + HZ // 10]) > 0.1
        and np.all(left[stop].max(1) > 0.005)
        and np.linalg.norm(pos[stop] - pos[stop.start], axis=1).max() < 2
        and speed[stop].max() < 5,
        "No stable fingertip brake before pickup",
    )
    high = pos[:, 2] - RADIUS
    airborne = np.flatnonzero(high > 3)
    require(
        len(airborne) > HZ // 2
        and airborne[0] > stop.stop
        and (np.diff(airborne) == 1).all()
        and (high >= 60).sum() >= HZ // 3,
        "Missing sustained lift after stop",
    )
    grasp = left[airborne] > 0.005
    require(
        not desk[airborne].any()
        and grasp[:, 0].all()
        and (grasp.sum(1) >= 3).all()
        and grasp.all(1).any(),
        "Missing opposing five-finger grasp",
    )
    last = np.flatnonzero(touch[:, 0])[-1]
    end = slice(-HZ // 2, None)
    require(
        airborne[-1] < last < len(pos) - HZ // 2
        and (desk[last:] > 0).all()
        and abs(high[last:]).max() < RIGID_MM
        and np.linalg.norm(pos[last:] - pos[last], axis=1).max() < 3
        and np.linalg.norm(pos[end] - pos[-1], axis=1).max() < 0.5
        and speed[end].max() < 1,
        "Not released and settled on desk",
    )
    return {
        "catch_mm": pos[catch].tolist(),
        "overshoot_mm": float(overshoot),
        "brake_steps": [stop.start + 1, stop.stop],
        "brake_max_mm_s": float(speed[stop].max()),
        "lift_steps": [int(airborne[0] + 1), int(airborne[-1] + 1)],
        "peak_lift_mm": float(high.max()),
        "min_pad_count": int(grasp.sum(1).min()),
        "last_touch_step": int(last + 1),
        "settled_motion_mm": float(np.linalg.norm(pos[end] - pos[-1], axis=1).max()),
        "final_mm": pos[-1].tolist(),
    }


def verify(*, poses, velocities, links, names, contacts, masses, materials, plan_ticks, steps):
    poses, links, velocities = map(np.asarray, (poses, links, velocities))
    require(
        steps == plan_ticks * SUBSTEPS
        and steps > HZ
        and len(names) == 66
        and set(names) == reporting_names(),
        "Missing 480 Hz motion or robot links",
    )
    for arr, count in ((poses, 2), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid poses",
        )
    require(velocities.shape == (steps, 6) and np.isfinite(velocities).all(), "Invalid velocities")
    require(np.allclose(masses, MASSES), "Unexpected masses")
    require(
        np.shape(materials) == (2, 1, 3) and np.allclose(np.asarray(materials)[:, 0], MATERIALS),
        "Unexpected surface material",
    )
    pos = (poses[:, 0, :3] - ORIGIN) * 1000
    vel = velocities[:, :3].astype(float) * 1000
    require(
        np.linalg.norm(pos[0] - [START, 0, RADIUS]) < 0.5
        and pos[:, 2].min() >= RADIUS - RIGID_MM
        and np.linalg.norm(np.diff(pos, axis=0), axis=1).max() < 2,
        "Invalid start or discontinuous baseball motion",
    )
    tissue_shift = np.linalg.norm(poses[:, 1, :3] - poses[0, 1, :3], axis=1).max() * 1000
    require(tissue_shift < 1, "Tissues moved")
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    touch, forces, desk, safety = contacts_by_step(contacts, steps, names, elbow)
    left, right = (np.flatnonzero(t) for t in touch.T)
    require(len(left) and len(right) and right[-1] + 2 < left[0], "No independent pass")
    start, release, catch = int(right[0]), int(right[-1]), int(left[0])
    require(
        np.max(forces[:, 1]) > 0.1
        and abs(pos[start, 0] - START) < 1
        and pos[start, 0] - pos[release, 0] >= 15
        and (desk[start : release + 1] > 0).all(),
        "Missing right pad push on desk",
    )
    free = slice(release + 1, catch)
    flight = free_roll(pos[free], poses[free, 0, 3:], vel[free], desk[free])
    caught = recovery(pos, vel, touch, forces, desk, catch)

    palms = [links[:, names.index(side + "_hand_base_link")] for side in SIDES]
    for side, palm in zip(SIDES, palms, strict=True):
        verify_hand_posture(palm[:, 3:], side)
    waiting = palms[0][start:catch]
    require(
        np.linalg.norm(waiting[:, :3] - waiting[0, :3], axis=1).max() < 0.005
        and ZONE[0] <= waiting[0, 0] * 1000 <= ZONE[1]
        and np.min(waiting[:, 2] - ORIGIN[2]) > 0.08,
        "Left hand was not waiting above the catch zone",
    )
    require(
        palms[1][start, 0] - palms[1][release, 0] > 0.015
        and palms[1][catch, 2] - palms[1][start, 2] > 0.05,
        "Right hand did not push and withdraw",
    )
    push = verify_hand_posture(palms[1][:, 3:], "right", touch[:, 1], min_down=0.5)
    arrest = palms[0][start : caught["brake_steps"][1], 3:]
    brake = verify_hand_posture(arrest, "left", min_overhand=None, min_inward=0.7)
    grasp = verify_hand_posture(palms[0][:, 3:], "left", forces[:, 0, 0] > 0, min_down=0.8)
    return {
        **flight,
        **caught,
        "push_steps": [start + 1, release + 1],
        "free_steps": [release + 2, catch],
        "catch_step": catch + 1,
        "tissue_shift_mm": float(tissue_shift),
        "safety": safety,
        "posture": {"push": push, "brake": brake, "grasp": grasp},
    }


def verify_mt(samples, regions, result, ticks):
    """Check raw Viewer data at 60 Hz against the measured 480 Hz contact windows."""
    require(
        len(samples) == ticks
        and all(
            row["tick"] == i
            and row["sensor_ticks"] == [i, i]
            and row["step"] == i * SUBSTEPS
            and 0 <= row["matrix_error"] < 2e-6
            for i, row in enumerate(samples, 1)
        ),
        "MT and displayed physics out of sync",
    )
    steps = np.arange(1, ticks + 1) * SUBSTEPS

    def window(name):
        first, last = result[name]
        mask = (first <= steps) & (steps <= last)
        require(mask.any(), "Missing MT window " + name)
        return mask

    free, push, brake, lift = map(window, ("free_steps", "push_steps", "brake_steps", "lift_steps"))
    catch = (steps >= result["catch_step"]) & (steps < result["catch_step"] + HZ // 10)
    metrics = {"free_ticks": int(free.sum()), "lag_ticks": 0}
    for side in SIDES:
        require(
            all(row[side]["targets"] == ["/World/Objects/baseball"] for row in samples),
            "Wrong MT target",
        )
        depth, marker, pressure = (
            np.array([row[side][key] for row in samples])
            for key in ("depth_mm", "marker_mm", "pressure")
        )
        labels = np.asarray(regions[side])
        require(
            depth.shape == marker.shape == (ticks, 5)
            and pressure.shape == (ticks, 451)
            and labels.shape == (451,)
            and all(np.isfinite(a).all() and a.min() >= 0 for a in (depth, marker, pressure)),
            "Invalid MT evidence",
        )
        require(
            all(not a[free].any() for a in (depth, marker, pressure)),
            "MT contact during free roll",
        )
        tips = []
        for finger in DIGITS:
            mask = labels == finger + "_tip"
            require(mask.any(), "Missing MT fingertip region")
            tips.append(pressure[:, mask].max(1))
        active = (depth > 0.15) & (np.column_stack(tips) > 0)
        if side == "right":
            require(active[push].any(), "Missing right push MT")
            windows = {"push": push}
        else:
            require(active[catch].any() and active[brake].any(1).all(), "Missing catch or brake MT")
            count = active[lift].sum(1)
            require(count.min() >= 3, "Fewer than three active fingers during lift")
            metrics["min_lift_fingers"] = int(count.min())
            metrics["lift_ticks"] = int(lift.sum())
            windows = {"catch": catch, "brake": brake, "lift": lift}
        for key, mask in windows.items():
            metrics[key] = {
                "peak_depth_mm": float(depth[mask].max()),
                "peak_pressure": float(pressure[mask].max()),
            }
    return metrics
