"""Acceptance from measured free-body motion and PhysX impulses at 480 Hz."""

from collections import defaultdict
from functools import lru_cache
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .safety import RIGID_MM, require, verify_hand_posture, verify_motion

TASK = "daily_tabletop_unscrew_bottle_cap"
MODELS = Path(__file__).parents[1] / "models"
BODIES = ("bottle", "cap")
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")
HZ = 480
SUBSTEPS = 8
ORIGIN = np.array([0.035, 0.460, 0.8225])
WATER_ML = 450
MASSES = (WATER_ML * 0.998e-3 + 0.025, 0.00618941)
GRIP = (0.95, 0.90)
THREAD = (0.23, 0.20)
RADIUS = 31.7
CAP_RADIUS = 20.0
CAP_BASE = 196.0
MOUTH = 218.5
RISE = 0.047  # mm per degree on all three cam tracks
LUG_BOTTOM = 7.5
LUG_HEIGHT = 1.9
LUG_HALF = 5.0
LUG_RADIUS = 18.1
TRACK_END = 36.0
PLAY = 0.8
RAIL_HEIGHT = 2.3
EXIT_ANGLE = TRACK_END + LUG_HALF
RAIL_TOP = CAP_BASE + LUG_BOTTOM + LUG_HEIGHT + PLAY + RAIL_HEIGHT + RISE * TRACK_END
REST = HZ * 2


@lru_cache
def reporting_names():
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName()
        for p in stage.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0
    )


@lru_cache
def vertices():
    """Extreme projections on the union of the cooked hull inputs."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
    return tuple(
        np.concatenate(
            [
                np.asarray(child.GetAttribute("points").Get(), float) * 1000
                for child in stage.GetPrimAtPath("/Objects/" + name).GetChildren()
            ]
        )
        for name in BODIES
    )


def first(mask, message):
    hits = np.flatnonzero(mask)
    require(len(hits), message)
    return int(hits[0])


def relative(pos, rot):
    """Measure cap travel along, and CCW yaw about, the moving bottle axis."""
    local = rot[:, 0].transpose(0, 2, 1)
    offset = np.einsum("nij,nj->ni", local, pos[:, 1] - pos[:, 0])
    basis = local @ rot[:, 1]
    yaw = np.rad2deg(np.unwrap(np.arctan2(basis[:, 1, 0], basis[:, 0, 0])))
    return offset, basis, yaw


def thread_motion(pos, rot, rail_load):
    offset, basis, yaw = relative(pos, rot)
    rise = offset[:, 2] - CAP_BASE
    error = np.linalg.norm(offset[:, :2], axis=1)
    # The last edge of each lug must clear the end of its ramp in azimuth
    # before the lowest lug edge can pass above the upper retaining rail.
    slope = np.linalg.norm(basis[:, 2, :2], axis=1)
    lug_low = offset[:, 2] + (LUG_BOTTOM - RISE * LUG_HALF) * basis[:, 2, 2] - LUG_RADIUS * slope
    skirt_low = offset[:, 2] - CAP_RADIUS * slope
    start = first(yaw >= 1, "No CCW motion")
    exit_index = first(yaw >= EXIT_ANGLE, "Did not turn past the end of the thread")
    unlocked = first(lug_low > RAIL_TOP, "Lugs did not clear the upper rail")
    clear = first(skirt_low > MOUTH, "Skirt never cleared mouth")
    require(0 < start < exit_index < unlocked < clear, "Out-of-order thread release")
    require(
        abs(yaw[0]) < 0.5 and abs(rise[0]) < 0.3 and error[0] < 0.3,
        "Closure not initially seated",
    )
    require(error[: clear + 1].max() < 2.5, "Off-axis removal")
    require(np.min(yaw[:clear]) > -1, "Clockwise opening")
    twist = yaw[start : unlocked + 1]
    reverse = np.maximum(-np.diff(twist), 0).sum()
    require(
        reverse < 1 and np.min(yaw[exit_index : clear + 1]) >= EXIT_ANGLE - 0.5,
        "Reversed on thread",
    )
    # Includes the clearance above the lug and the 0.15 mm seat allowance.
    phase = rise[: exit_index + 1] - RISE * yaw[: exit_index + 1]
    require(
        phase.min() > -0.15 - RIGID_MM and phase.max() < PLAY + RIGID_MM,
        "Lift bypassed thread pitch",
    )
    loaded = np.flatnonzero(rail_load[start:exit_index] > 0.005) + start
    require(
        len(loaded) >= HZ // 10 and np.ptp(yaw[loaded]) > 20 and rise[exit_index] > 1.3,
        "Missing load along the helical ramp",
    )
    above = np.flatnonzero(skirt_low > MOUTH)
    require(
        np.all(np.diff(above) == 1) and skirt_low.max() > MOUTH + 10,
        "Incomplete lift or reseating",
    )
    require(error[above[-1]] > RADIUS + CAP_RADIUS, "Did not move clear before lowering")
    return (
        start,
        clear,
        {
            "turn_step": start + 1,
            "thread_exit_step": exit_index + 1,
            "release_step": unlocked + 1,
            "mouth_clear_step": clear + 1,
            "turn_deg": float(yaw[clear] - yaw[0]),
            "reverse_deg": float(reverse),
            "thread_rise_mm": float(rise[exit_index]),
            "ramp_load_steps": len(loaded),
            "peak_clearance_mm": float(skirt_low.max() - MOUTH),
            "max_axis_error_mm": float(error[: clear + 1].max()),
        },
    )


def rest_metrics(pos, rot):
    # Include both endpoints of the two-second interval. The diagonal of
    # each vertex's bounding box bounds the distance between ANY two samples.
    final = []
    drift = []
    for i, points in enumerate(vertices()):
        # The excursion of an interior point is bounded by the largest
        # excursion of its convex combination's vertices. The same holds
        # for the support planes. Avoid a full time x mesh allocation.
        points = points[ConvexHull(points).vertices]
        xyz = points @ rot[-REST - 1 :, i].transpose(0, 2, 1) + pos[-REST - 1 :, i, None]
        excursion = np.linalg.norm(np.ptp(xyz, axis=0), axis=1).max()
        require(excursion < 0.5, "Objects did not settle for two seconds")
        require(np.abs(xyz[:, :, 2].min(axis=1)).max() <= RIGID_MM, "Object not flat on desk")
        drift.append(float(excursion))
        final.append(xyz[-1])
    # The separating plane distance is a conservative lower bound on the
    # nearest surface gap, including every knurl and the full bottle base.
    axis = pos[-1, 1, :2] - pos[-1, 0, :2]
    axis = axis / max(np.linalg.norm(axis), 1e-9)
    gap = (final[1][:, :2] @ axis).min() - (final[0][:, :2] @ axis).max()
    require(gap >= 10, "Bottle and cap too close")
    return {"rest_seconds": REST / HZ, "drift_bound_mm": drift, "gap_lower_bound_mm": float(gap)}


def contact_loads(contacts, count, names, elbow):
    pads = {
        f"{side}_{digit}_DIP_Link": (i, j)
        for i, side in enumerate(SIDES)
        for j, digit in enumerate(DIGITS)
    }
    pairs = defaultdict(float)
    loads = np.zeros((count, 2, 5))
    desk = np.zeros((count, 2))
    ramps = np.zeros(count)
    coupled = np.zeros(count, bool)
    touching = np.zeros(count, bool)
    for step, a, b, kind, force, depth, key_a, key_b, x, y, z, nx, ny, nz in contacts:
        require(
            1 <= step <= count
            and force >= 0
            and all(map(isfinite, (force, depth, x, y, z, nx, ny, nz)))
            and abs(nx * nx + ny * ny + nz * nz - 1) < 0.001,
            "Invalid contact report",
        )
        t = step - 1
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        if a in names or b in names:
            touching[t] = True
            if (a in names and b in names) or "desk" in (a, b):
                continue  # Pass every such pair to the common safety gate.
            link, obj, surface = (a, b, key_b) if a in names else (b, a, key_a)
            require(link in pads and kind == "soft", "Only compliant fingertips may grasp")
            i, digit = pads[link]
            require(
                obj == BODIES[i]
                and (surface == "barrel" if i == 0 else surface.startswith("knurl_")),
                "Wrong hand or contact surface",
            )
            if abs(nz) < 0.6:
                loads[t, i, digit] += force
        elif "desk" in (a, b):
            obj, surface, up = (a, key_a, nz) if b == "desk" else (b, key_b, -nz)
            require(obj in BODIES and kind == "rigid", "Invalid table pair")
            if (
                up > 0.9
                and abs(z - ORIGIN[2]) < 0.001
                and (
                    surface.startswith("foot_")
                    if obj == "bottle"
                    else surface.startswith("knurl_")
                )
            ):
                desk[t, BODIES.index(obj)] += force * up
        else:
            require({a, b} == set(BODIES) and kind == "rigid", "Unexpected contact pair")
            coupled[t] = True
            cap, neck, up = (key_a, key_b, nz) if a == "cap" else (key_b, key_a, -nz)
            if cap.startswith("lug_") and neck.startswith("lower_") and up > 0.8:
                ramps[t] += force * up
    return desk, loads, ramps, coupled, touching, verify_motion(elbow, pairs, names)


def check_wrap(side, active, held, links, names, center, rotation):
    """Check actual DIP origins in the moving body frame, including thumb opposition."""
    ids = [names.index(f"{side}_{digit}_DIP_Link") for digit in DIGITS]
    local = ((links[held][:, ids, :3] - center[held, None]) @ rotation[held]) * 1000
    xy = local[:, :, :2]
    radii = np.linalg.norm(xy, axis=2)
    shell = RADIUS if side == "left" else CAP_RADIUS
    require(np.all(np.abs(radii[active[held]] - shell) < 36), "Fingertip away from grasp surface")
    unit = xy / np.maximum(radii[:, :, None], 1e-9)
    opposed = (unit[:, 1:] * unit[:, :1]).sum(2) < -0.5
    require(np.all((opposed & active[held, 1:]).sum(1) >= 2), "Thumb not opposing two fingers")


def verify(*, poses, links, names, contacts, masses, materials, steps):
    """All events are inferred from independent body/link measurements, never command labels."""
    require(
        steps > REST + HZ
        and steps % SUBSTEPS == 0
        and len(names) == 66
        and set(names) == reporting_names(),
        "Incomplete 480 Hz trace",
    )
    poses, links = np.asarray(poses, float), np.asarray(links, float)
    for arr, count in ((poses, 2), (links, 66)):
        require(
            arr.shape == (steps, count, 7)
            and np.isfinite(arr).all()
            and np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5),
            "Invalid pose samples",
        )
    require(np.allclose(masses, MASSES), "Unexpected masses")
    material = [[*THREAD, 0], [*GRIP, 0]]
    require(
        np.shape(materials) == (2, 2, 3) and np.allclose(materials, [material, material]),
        "Unexpected friction or restitution",
    )
    pos = (poses[:, :, :3] - ORIGIN) * 1000
    rot = Rotation.from_quat(poses[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(steps, 2, 3, 3)
    require(np.linalg.norm(pos[0, 0]) < 0.5, "Unexpected bottle position")
    require(np.linalg.norm(np.diff(pos, axis=0), axis=2).max() < 2, "Discontinuous translation")
    require(np.linalg.norm(np.diff(rot, axis=0), axis=(2, 3)).max() < 0.05, "Rotation jump")
    tilt = np.degrees(np.arccos(np.clip(rot[:, :, 2, 2], -1, 1)))
    require(
        tilt[:, 0].max() < 3 and tilt[:, 1].max() < 8 and tilt[-REST - 1 :].max() < 1,
        "Bottle or cap tilted",
    )
    # Check the foot and the centre of the mouth, including drift caused by tilt.
    foot = pos[:, 0]
    top = foot + MOUTH * rot[:, 0, :, 2]
    drift = max(np.linalg.norm(p[:, :2] - p[0, :2], axis=1).max() for p in (foot, top))
    require(drift <= 20, "Bottle drift exceeded 20 mm")
    low = foot[:, 2] - 27.8 * np.linalg.norm(rot[:, 0, 2, :2], axis=1)
    require(np.abs(low).max() <= RIGID_MM, "Bottle base off table")
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    desk, loads, ramps, coupled, touching, safety = contact_loads(
        contacts, steps, set(names), elbow
    )
    require((desk[:, 0] > 0.1).all(), "Missing continuous bottle support")
    require(coupled[:HZ].all(), "Cap not seated on the mouth")
    start, clear, thread = thread_motion(pos, rot, ramps)
    landed = first(desk[:, 1] > 0.005, "Cap did not land on the desk")
    require(
        clear < landed < steps - REST and not coupled[clear:].any(), "Recontact or early landing"
    )
    require(
        (desk[-REST - 1 :, 1] > 0.01).all() and not touching[-REST - 1 :].any(),
        "Missing free rest",
    )
    speed = np.linalg.norm(pos[landed, 1] - pos[landed - 1, 1]) * HZ
    require(speed < 100, "Hard landing")
    grips = {}
    for i, side in enumerate(SIDES):
        active = loads[:, i] > 0.005
        both = active[:, 0] & (active[:, 1:].sum(axis=1) >= 2)
        onset = first(both, f"Missing {side} opposing grasp")
        last = int(np.flatnonzero(both)[-1])
        require(
            onset < start and last >= landed and both[onset : last + 1].all(),
            f"Interrupted {side} grasp before set-down",
        )
        check_wrap(side, active, both, links, names, poses[:, i, :3], rot[:, i])
        palm = links[:, names.index(side + "_hand_base_link")]
        verify_hand_posture(palm[:, 3:], side)
        if side == "left":
            posture = verify_hand_posture(
                palm[:, 3:],
                side,
                both,
                tool_axes=rot[:, 0, :, 2],
                min_overhand=None,
                min_inward=0.75,
                min_web_cos=0.85,
            )
        else:
            posture = verify_hand_posture(palm[:, 3:], side, both, min_down=0.8)
            # Compare the physical hand's in-plane rotation to that of the closure.
            web = Rotation.from_quat(palm[start : clear + 1, 3:]).as_matrix()[:, :, 1]
            angle = np.unwrap(np.arctan2(web[:, 1], web[:, 0]))
            hand_turn = np.degrees(angle - angle[0])
            cap_turn = relative(pos[start : clear + 1], rot[start : clear + 1])[2]
            require(
                np.max(np.abs(hand_turn - (cap_turn - cap_turn[0]))) < 6,
                "Hand did not turn with cap",
            )
            posture["turn_deg"] = float(hand_turn[-1])
        grips[side] = {
            "steps": [onset + 1, last + 1],
            "min_digits": int(active[both].sum(1).min()),
            "posture": posture,
        }
    require(
        grips["left"]["steps"][0] < grips["right"]["steps"][0]
        and grips["left"]["steps"][1] > grips["right"]["steps"][1],
        "Steady the bottle before and through cap handling",
    )
    withdrawal = np.linalg.norm(links[-REST - 1 :, :, :3] - links[0, :, :3], axis=2).max()
    require(withdrawal < 0.005, "Withdraw both arms before free rest")
    return {
        "steps": steps,
        **thread,
        **rest_metrics(pos, rot),
        "grips": grips,
        "safety": safety,
        "bottle_min_support_N": float(desk[:, 0].min()),
        "bottle_foot_drift_mm": float(np.linalg.norm(foot[:, :2] - foot[0, :2], axis=1).max()),
        "bottle_drift_mm": float(drift),
        "peak_tilt_deg": tilt.max(0).tolist(),
        "landing_step": landed + 1,
        "landing_speed_mm_s": float(speed),
        "home_error_mm": float(withdrawal * 1000),
    }


def verify_mt(steps, depth_mm, pressure, regions, result):
    """Audit each native 30 Hz video sample against both measured grip windows."""
    expected = np.arange(2 * SUBSTEPS, result["steps"] + 1, 2 * SUBSTEPS)
    require(np.array_equal(steps, expected), "Missing or out-of-sync MT frame")
    depth, pressure = np.asarray(depth_mm), np.asarray(pressure)
    for a, n in ((depth, 5), (pressure, 451)):
        require(
            a.shape == (len(expected), 2, n) and np.isfinite(a).all() and (a >= 0).all(),
            "Invalid MT readings",
        )
        require(not a[-1].any(), "Residual MT at rest")
    metrics = {}
    for i, side in enumerate(SIDES):
        start, end = result["grips"][side]["steps"]
        held = (expected >= start) & (expected <= end)
        require(held.any(), "Empty MT window")
        tips = []
        for digit in DIGITS:
            mask = np.asarray(regions[side]) == digit + "_tip"
            require(mask.shape == (451,) and mask.any(), "Missing pressure region")
            tips.append(pressure[held, i][:, mask].max(1))
        tips = np.column_stack(tips)
        live = (depth[held, i] > 0.15) & (tips > 0)
        require(live[:, 0].all() and (live.sum(1) >= 3).all(), f"Lost three-finger {side} MT")
        metrics[side] = {
            "frames": int(held.sum()),
            "min_digits": int(live.sum(1).min()),
            "min_depth_mm": depth[held, i].min(0).tolist(),
            "min_tip_pressure": tips.min(0).tolist(),
            "peak_depth_mm": float(depth[:, i].max()),
        }
    return metrics
