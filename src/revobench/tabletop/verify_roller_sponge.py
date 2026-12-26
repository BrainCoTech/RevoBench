"""Audit both strokes from measured PhysX poses and contact forces."""

from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "proposal_55_roller_sponge"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("pin", "sponge")
MASSES = (0.135, 0.065)
BARREL = (0.75, 0.6, 0.0)
GRIP = (0.18, 0.13, 0.0)
FOAM = (1.2, 1.0, 0.0)
RADIUS = 21.0
HANDLE = 15.5
HALF_BARREL = 49.0
SPAN = 111.208
WIDTH = 79.275
HEIGHT = 18.142
ORIGIN = np.array([0.0, 0.485, 0.8225])
PARK = -105.0
HZ, SUBSTEPS = 480, 8
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
FINGERS = {
    f"{side}_{digit}_DIP_Link": (i, j)
    for i, side in enumerate(SIDES)
    for j, digit in enumerate(DIGITS)
}


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


def contact_history(contacts, n, names, elbow):
    """Accumulate impulses per pad and retain every overlap for the rigid audit."""
    pairs = defaultdict(float)
    load = np.zeros(n)
    desk = np.zeros(n)
    support = np.zeros(n)
    pads = np.zeros((n, 2, 5))
    touch = np.zeros(n, bool)
    footprint = []
    for step, a, b, kind, force, depth, section, x, y, z in contacts:
        require(
            1 <= step <= n and force >= 0 and np.isfinite([force, depth, x, y, z]).all(),
            "Invalid contact sample",
        )
        i = step - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if "pin" in (a, b):
            other = b if a == "pin" else a
            if other in ("desk", "sponge"):
                require(kind == "rigid" and section == "barrel", "Wrong rolling surface")
                if other == "desk":
                    desk[i] += force
                elif force > 0:
                    footprint.append((i, x, y, z))
                    load[i] += force
            else:
                require(other in FINGERS, "Unexpected pin contact with " + other)
                hand, digit = FINGERS[other]
                require(section == SIDES[hand], "Wrong handle")
                touch[i] = True
                if kind == "soft":
                    pads[i, hand, digit] += force
        elif "sponge" in (a, b):
            require("desk" in (a, b) and kind == "rigid", "Unexpected sponge contact")
            support[i] += force
    safety = verify_motion(elbow, pairs, set(names))
    require(footprint and support.any(), "No barrel contact on supported sponge")
    safety["barrel_sponge_max_mm"] = max(
        d for (a, b, _), d in pairs.items() if {a, b} == set(BODIES)
    )
    return pads, touch, load, desk, support, np.asarray(footprint), safety


def stroke(pos, orientation, contact_y, direction):
    """Integrate signed axial rotation in the moving sponge frame.

    For motion along +Y, the pin turns around -X, so the velocity of
    its lowest point relative to its centre is along -Y. Compare individual
    increments too, so compensating spin cannot disguise a slide.
    """
    delta = direction * np.diff(pos[:, 1])
    travel = delta.sum()
    covered = direction * (contact_y[-1] - contact_y[0])
    require(min(covered, travel) >= 0.8 * SPAN, "Less than 80% contact coverage")
    require(np.maximum(-delta, 0).sum() < 0.03 * travel, "Reversed within a stroke")
    angle = (orientation[:-1].inv() * orientation[1:]).as_rotvec()[:, 0]
    arc = -direction * angle * RADIUS
    slip = np.abs(arc - delta).sum() / travel
    require(abs(arc.sum() - travel) < 0.15 * travel and slip < 0.15, "Axial slip")
    return {
        "distance_mm": float(travel),
        "contact_mm": float(covered),
        "coverage": float(min(covered, travel) / SPAN),
        "angle_rad": float(angle.sum()),
        "arc_mm": float(arc.sum()),
        "rolling_ratio": float(arc.sum() / travel),
        "slip_fraction": float(slip),
    }


def roll(poses, phases, pads, load, desk, support, footprint):
    """Measure the entire commanded out-and-back window, including reversal."""
    labels = np.repeat(phases, SUBSTEPS)
    out, back = (np.flatnonzero(labels == label) for label in ("Roll forward", "Roll back"))
    require(len(out) and len(back) and out[-1] < back[0], "Missing forward or return stroke")
    start, stop = int(out[0]), int(back[-1] + 1)
    work = slice(start, stop)
    require(
        (np.diff(out) == 1).all()
        and (np.diff(back) == 1).all()
        and (labels[out[-1] + 1 : back[0]] == "Reverse").all(),
        "Interrupted stroke",
    )
    require(
        (load[work] > 0).all() and not desk[work].any() and (support[work] > 0).all(),
        "Interrupted barrel contact",
    )
    active = pads[work] > 0.005
    require(active[:, :, 0].all() and active.sum(2).min() >= 3, "Missing opposing fingertips")

    pin, foam = (Rotation.from_quat(p[:, 3:]) for p in poses.transpose(1, 0, 2))
    relative = foam.inv() * pin
    pos = foam.inv().apply(poses[:, 0, :3] - poses[:, 1, :3]) * 1000
    axes = relative[work].as_matrix()[:, :, 0]
    gap = pos[work, 2] - HEIGHT / 2 - RADIUS
    require(
        (axes[:, 0] > 0.995).all()
        and abs(pos[work, 0]).max() < HALF_BARREL - WIDTH / 2
        and abs(gap).max() <= RIGID_MM,
        "Barrel outside sponge surface",
    )
    # Check individual compressive contact points, including the two ends
    # of the support line. The rounded shoulders do not count as a stroke.
    i = footprint[:, 0].astype(int)
    xyz = footprint[:, 1:]
    local = pin[i].inv().apply(xyz - poses[i, 0, :3]) * 1000
    top = foam[i].inv().apply(xyz - poses[i, 1, :3]) * 1000
    require(
        (abs(local[:, 0]) <= HALF_BARREL + RIGID_MM).all()
        and (abs(np.linalg.norm(local[:, 1:], axis=1) - RADIUS) <= RIGID_MM).all()
        and (abs(top[:, 0]) <= WIDTH / 2 + RIGID_MM).all()
        and (abs(top[:, 1] - pos[i, 1]) <= RIGID_MM).all()
        and (abs(top[:, 2] - HEIGHT / 2) <= RIGID_MM).all()
        and (abs(top[:, 1]) <= SPAN / 2 + RIGID_MM).all(),
        "Contact outside cylindrical face or sponge top",
    )
    y = np.bincount(i, top[:, 1], minlength=len(load)) / np.maximum(
        1, np.bincount(i, minlength=len(load))
    )
    return {
        "work_steps": [start + 1, stop],
        "forward": stroke(pos[out], relative[out], y[out], 1),
        "return": stroke(pos[back], relative[back], y[back], -1),
        "min_load_n": float(load[work].min()),
        "min_fingers": active.sum(2).min(0).tolist(),
        "min_gap_mm": float(gap.min()),
        "max_gap_mm": float(gap.max()),
    }


def carry_and_release(pos, velocities, load, desk, touch, pads):
    """Require two supported carries separated by a rolling interval."""
    first, last = np.flatnonzero(load)[[0, -1]]
    require(first > 0 and last < len(pos) - 1, "Missing transfer")
    height = pos[:, 2] - RADIUS
    peaks = []
    for start, stop in ((0, first), (last + 1, len(pos))):
        air = np.flatnonzero(height[start:stop] > HEIGHT + 5) + start
        require(
            len(air) >= HZ // 4
            and (np.diff(air) == 1).all()
            and height[air].max() > HEIGHT + 15
            and not desk[air].any(),
            "Missing lift clear of sponge",
        )
        grasp = pads[air] > 0.005
        require(grasp[:, :, 0].all() and (grasp.sum(2) >= 3).all(), "Unsupported transfer")
        peaks.append(float(height[air].max()))
    require(touch.any(), "Missing grasp")
    release = int(np.flatnonzero(touch)[-1])
    end = slice(-HZ // 2, None)
    speed = np.linalg.norm(velocities[end, :, :3], axis=2).max() * 1000
    spin = np.linalg.norm(velocities[end, :, 3:], axis=2).max()
    require(
        last < release < len(pos) - HZ // 2
        and (desk[release:] > 0).all()
        and np.max(abs(height[release:])) < RIGID_MM
        and np.linalg.norm(pos[-1] - [0, PARK, RADIUS]) < 10
        and np.linalg.norm(pos[release:] - pos[release], axis=1).max() < 3
        and np.linalg.norm(pos[end] - pos[-1], axis=1).max() < 0.5
        and speed < 1
        and spin < 0.05,
        "Pin not released and settled on desk",
    )
    return {
        "lift_heights_mm": peaks,
        "last_touch_step": release + 1,
        "final_mm": pos[-1].tolist(),
        "settled_max_mm_s": float(speed),
        "settled_max_rad_s": float(spin),
    }


def verify(
    *, poses, velocities, links, names, contacts, masses, materials, phases, plan_ticks, steps
):
    """Check the complete measured 480 Hz trace, in SI units with xyzw quaternions."""
    poses, links, velocities = map(np.asarray, (poses, links, velocities))
    names = list(names)
    require(
        steps == plan_ticks * SUBSTEPS
        and len(phases) == plan_ticks
        and steps > HZ
        and len(names) == 66
        and set(names) == reporting_names(),
        "Missing motion or reporting links",
    )
    for arr, count in ((poses, 2), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid poses",
        )
    require(
        velocities.shape == (steps, 2, 6) and np.isfinite(velocities).all(),
        "Invalid velocities",
    )
    require(np.allclose(masses, MASSES), "Unexpected masses")
    require(
        len(materials) == 2
        and np.shape(materials[0]) == (3, 3)
        and np.shape(materials[1]) == (1, 3)
        and np.allclose(materials[0], [BARREL, GRIP, GRIP])
        and np.allclose(materials[1], [FOAM]),
        "Unexpected pin or sponge materials",
    )
    pos, sponge = ((p[:, :3] - ORIGIN) * 1000 for p in poses.transpose(1, 0, 2))
    shift = np.linalg.norm(sponge[:, :2] - sponge[0, :2], axis=1).max()
    require(shift <= 20, "Sponge moved over 20 mm")
    require(
        np.linalg.norm(pos[0] - [0, PARK, RADIUS]) < RIGID_MM
        and np.linalg.norm(sponge[0] - [0, 0, HEIGHT / 2]) < RIGID_MM
        and np.min(pos[:, 2]) >= RADIUS - RIGID_MM
        and np.max(abs(sponge[:, 2] - HEIGHT / 2)) <= RIGID_MM
        and np.linalg.norm(np.diff(pos, axis=0), axis=1).max() < 2,
        "Invalid initial placement, lift or motion",
    )
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    pads, touch, load, desk, support, footprint, safety = contact_history(
        contacts, steps, names, elbow
    )
    rolling = roll(poses, phases, pads, load, desk, support, footprint)
    transfers = carry_and_release(pos, velocities, load, desk, touch, pads)
    posture = {}
    axis = Rotation.from_quat(poses[:, 0, 3:]).as_matrix()[:, :, 0]
    for sign, side in zip((1, -1), SIDES, strict=True):
        palm = links[:, names.index(side + "_hand_base_link")]
        verify_hand_posture(palm[:, 3:], side)
        posture[side] = verify_hand_posture(
            palm[:, 3:],
            side,
            touch,
            tool_axes=sign * axis,
            min_down=0.8,
            min_web_cos=0.8,
            max_pitch_deg=5,
        )
        require(
            (sign * palm[touch, 0] < -0.06).all()
            and np.linalg.norm(palm[-1, :3] - palm[0, :3]) < 0.01
            and palm[-1, 2] - palm[touch, 2].min() > 0.08,
            "Hands not on opposite handles or arms not withdrawn",
        )
    return {
        **rolling,
        **transfers,
        "sponge_shift_mm": float(shift),
        "safety": safety,
        "posture": posture,
    }


def verify_mt(samples, regions, result, ticks):
    """Require simultaneous optical depth and pressure on the same MT fingertips."""
    require(
        ticks == len(samples)
        and all(
            row["tick"] == i
            and row["step"] == i * SUBSTEPS
            and row["sensor_ticks"] == [i, i]
            and 0 <= row["matrix_error"] < 2e-6
            for i, row in enumerate(samples, 1)
        ),
        "MT and displayed physics out of sync",
    )
    steps = np.arange(1, ticks + 1) * SUBSTEPS
    start, stop = result["work_steps"]
    work = (steps >= start) & (steps <= stop)
    require(work.any() and stop <= ticks * SUBSTEPS, "Missing MT working interval")
    metrics = {
        "lag_ticks": 0,
        "work_ticks": int(work.sum()),
        "matrix_error": max(row["matrix_error"] for row in samples),
    }
    for side in SIDES:
        require(
            all(row[side]["targets"] == ["/World/Objects/pin"] for row in samples),
            "Wrong MT target",
        )
        depth, marker, pressure = (
            np.asarray([row[side][key] for row in samples])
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
        tips = []
        for digit in DIGITS:
            tip = labels == digit + "_tip"
            require(tip.any(), "Missing MT fingertip region")
            tips.append(pressure[:, tip].max(1))
        live = (depth[work] > 0.15) & (np.column_stack(tips)[work] > 0)
        count = live.sum(1)
        require(count.min() >= 3, f"Fewer than three active MT fingers on {side}")
        require(not depth[-1].any() and not pressure[-1].any(), "MT contact after release")
        metrics[side] = {
            "min_fingers": int(count.min()),
            "peak_work_depth_mm": float(depth[work].max()),
            "peak_work_pressure": float(pressure[work].max()),
            "peak_depth_mm": float(depth.max()),
        }
    return metrics
