"""Kinematics and force checks for the bamboo rolling mat."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .safety import require, verify_hand_posture, verify_motion

TASK = "unroll_bamboo_mat"
MODELS = Path(__file__).parents[1] / "models"
BODIES = tuple(f"slat_{i:02d}" for i in range(42))
ORIGIN = np.array([0.0, 0.349, 0.8225])
SPAN, PITCH, THICK = 300.0, 11.2, 4.4  # millimetres
GAP, PIN = 0.32, 2.0
MASS = 0.010
RADIUS, LEAD, FLAT = 40.8, 5.4, 2
STIFFNESS, DAMPING, LIMIT = 0.001, 0.0026, 21.7  # Nm/rad, Nm s/rad, degrees
BAMBOO = (0.63, 0.54, 0.0)
HZ, SUBSTEPS = 480, 8
CONTACT_COLUMNS = 10  # step, actor IDs, pad flag, normal N, depth mm, position xyz, normal y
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


def window(phases, name, minimum):
    ids = np.flatnonzero(phases == name)
    require(
        len(ids) >= minimum and ids[-1] - ids[0] + 1 == len(ids),
        f"Short or discontinuous {name} phase",
    )
    return slice(int(ids[0]), int(ids[-1] + 1))


def as_steps(ticks):
    return slice(ticks.start * SUBSTEPS, ticks.stop * SUBSTEPS)


def norm(value):
    return np.linalg.norm(value, axis=-1)


def dot(a, b):
    return (a * b).sum(axis=-1)


def check_chain(pos, rot, angles, first, middle, second):
    """Measure the coil from the links independently of the joint sensors."""
    x, y, z = rot.transpose(3, 0, 1, 2)
    pins = pos + PIN * z
    gaps = np.diff(pins, axis=1) - PITCH / 2 * (y[:, 1:] + y[:, :-1])
    bend = np.arctan2(dot(y[:, 1:], z[:, :-1]), dot(y[:, 1:], y[:, :-1]))
    require(
        norm(gaps).max() < 0.10
        and norm(x - x[:, :1]).max() < 1e-3
        and np.max(np.abs(angles - bend)) < 1e-3,
        "Separated strips or inconsistent hinge angles",
    )
    degrees = np.rad2deg(bend)
    require(
        degrees.min() >= -3
        and degrees.max() <= LIMIT + 1
        and np.abs(np.diff(degrees, axis=0)).max() < 10,
        "Hinge outside its physical travel",
    )
    yaw = np.rad2deg(np.arctan2(x[..., 1], x[..., 0]))
    require(np.abs(yaw).max() < 2 and np.abs(x[..., 2]).max() < 0.01, "Skewed roll")
    require(norm(np.diff(pos, axis=0)).max() < 5, "Discontinuous strip motion")
    drift = norm(pos[:, 0, :2])
    require(drift.max() < PITCH, "Exposed edge slid across the desk")

    height = pos[..., 2] - THICK / 2
    raised = (height > 5).sum(1)
    flat = (np.abs(height) < 0.6).sum(1)
    curl = degrees.sum(1)
    forward = pos[..., 1].max(1)
    before = slice(0, first.start)
    require(
        first.start >= HZ
        and curl[0] >= 720
        and curl[before].min() > 690
        and raised[before].min() >= 34
        and height[before].max(1).min() > 65
        and np.ptp(pos[before, :, 1], axis=1).max() < 105
        and flat[0] <= 3
        and np.abs(height[0, :2]).max() < 0.3,
        "Missing a stable initial coil and exposed edge",
    )

    # Test every free sample, not a convenient single frame. The leading
    # run must really be down, with a separate, still loadable roll beyond it.
    n = len(BODIES)
    mid = middle.start
    planted = np.abs(height[mid]) < 0.6
    travel = norm(pos[middle] - pos[mid]).max()
    unrolled = int(planted.sum())
    require(
        (flat[middle] == unrolled).all()
        and 0.40 * n <= unrolled <= 0.55 * n
        and n - unrolled >= 15
        and height[middle].max(1).min() > 45
        and np.abs(height[middle, :unrolled]).max() < 0.6
        and travel < 2
        and np.ptp(curl[middle]) < 4,
        "Missing stable half-unrolled mat between pushes",
    )
    require(raised[middle].min() >= 15, "Too few suspended strips after the first push")
    require(curl[middle].min() >= 240, "Insufficient residual curl after the first push")
    require(
        curl[first.start] - curl[mid] > 240
        and flat[mid] - flat[first.start] >= 13
        and forward[mid] - forward[first.start] > 150,
        "Insufficient first push contribution",
    )
    # The second push must begin with the remaining coil in place. Count
    # landings and rotation during the loaded interval, before any run-out.
    require(
        abs(curl[second.start] - curl[mid]) < 25
        and abs(flat[second.start] - unrolled) <= 1
        and abs(forward[second.start] - forward[mid]) < 12
        and flat[-1] - flat[second.start] >= 15
        and curl[second.start] - curl[-1] >= 240
        and forward[-1] - forward[mid] > 150,
        "Insufficient second push contribution",
    )

    # Ignore the first three slats, which seat under gravity at initialization.
    down = np.abs(height[:, 3:]) < 0.6
    landing = down.argmax(0)
    require(
        down.any(0).all()
        and landing[0] >= first.start
        and (np.diff(landing) > 0).all()
        and landing[unrolled - 3] >= second.start,
        "Missing successive strip landings",
    )
    progress = {}
    for label, interval, end in (("push1", first, mid), ("push2", second, len(flat) - 1)):
        start, last = interval.start, interval.stop - 1
        landed = ((landing >= start) & (landing <= last)).sum()
        drop = curl[start] - curl[last]
        advance = forward[last] - forward[start]
        require(
            landed >= 6 and drop > 85 and advance > 65,
            f"Roll did not unwrap under load during {label}",
        )
        progress[label] = {
            "loaded_landings": int(landed),
            "loaded_curl_drop_deg": float(drop),
            "loaded_front_travel_mm": float(advance),
            "new_landings": int(((landing >= start) & (landing <= end)).sum()),
            "added_flat_slats": int(flat[end] - flat[start]),
            "curl_drop_deg": float(curl[start] - curl[end]),
            "front_travel_mm": float(forward[end] - forward[start]),
        }
    return {
        "initial_curl_deg": float(curl[0]),
        "pre_push_curl_deg": float(curl[first.start]),
        "initial_raised_slats": int(raised[0]),
        "progress": progress,
        "mid_flat_slats": unrolled,
        "mid_flat_fraction": unrolled / n,
        "mid_unlaid_slats": n - unrolled,
        "mid_raised_slats_min": int(raised[middle].min()),
        "mid_curl_min_deg": float(curl[middle].min()),
        "mid_curl_max_deg": float(curl[middle].max()),
        "mid_drift_mm": float(travel),
        "last_landing_step": int(landing[-1] + 1),
        "near_edge_max_drift_mm": float(drift.max()),
        "pin_error_mm": float(norm(gaps).max()),
        "yaw_max_deg": float(np.abs(yaw).max()),
    }


def check_flat(pos, rot, angles):
    """Test both ends and the entire footprint of every strip at every sample."""
    x, y, z = rot.transpose(3, 0, 1, 2)
    # The conservative box encloses the bevels. Check both longitudinal ends
    # and both sides of each strip, including the outside strips of the mat.
    half = np.array([SPAN, PITCH - GAP, THICK]) / 2
    bottom = pos[..., 2] - half[2] * z[..., 2]
    error = np.abs(bottom) + half[0] * np.abs(x[..., 2]) + half[1] * np.abs(y[..., 2])
    joint = np.abs(np.rad2deg(angles))
    require(
        z[..., 2].min() > 0.999 and error.max() < 0.30 and joint.max() < 1.0,
        "A strip lifted, tilted or curled back",
    )
    edges = pos[:, :, None, :] + x[:, :, None, :] * np.array([-1, 1])[None, None, :, None] * half[0]
    stagger = np.ptp(edges[..., 0], axis=1)
    yaw = np.abs(np.rad2deg(np.arctan2(x[..., 1], x[..., 0])))
    require(stagger.max() < 4 and yaw.max() < 1, "Lateral edge misalignment")

    # Project the complete solids onto the common direction of unrolling.
    # A positive gap between all consecutive intervals excludes overlap of
    # any pair, even for a mat whose end-to-end span alone looks correct.
    fwd = np.cross([0, 0, 1], x[:, :1])
    fwd /= norm(fwd)[..., None]
    center = dot(pos, fwd)
    radius = np.abs(np.einsum("tnij,ti->tnj", rot, fwd[:, 0])) @ half
    lower, upper = center - radius, center + radius
    gap = lower[:, 1:] - upper[:, :-1]
    length = upper[:, -1] - lower[:, 0]
    require(gap.min() > 0.05, "Overlapping or reversed bamboo strips")
    require(np.abs(length - (len(BODIES) * PITCH - GAP)).max() < 1, "Incomplete spread")
    return {
        "slats": len(BODIES),
        "bottom_error_mm": float(error.max()),
        "max_hinge_deg": float(joint.max()),
        "length_min_mm": float(length.min()),
        "gap_min_mm": float(gap.min()),
        "edge_stagger_mm": float(stagger.max()),
        "yaw_max_deg": float(yaw.max()),
    }


def check_contacts(contacts, names, links, pos, rot, push1, middle, push2, withdrawal, rest):
    """Reconstruct loads from every reported point, including rigid shells."""
    count = len(links)
    actors = (*names, *BODIES, "desk")
    first, desk = len(names), len(actors) - 1
    rows = np.asarray(contacts)
    require(
        rows.ndim == 2
        and rows.shape[1] == CONTACT_COLUMNS
        and len(rows) > 0
        and np.isfinite(rows).all()
        and (rows[:, :4] == np.floor(rows[:, :4])).all(),
        "Invalid contact trace",
    )
    step, a, b, soft = rows[:, :4].astype(int).T
    step -= 1
    force, depth, normal_y = rows[:, 4], rows[:, 5], rows[:, 9]
    require(
        step.min() == 0
        and step.max() == count - 1
        and np.isin(np.diff(step), (0, 1)).all()
        and min(a.min(), b.min()) >= 0
        and max(a.max(), b.max()) <= desk
        and (a != b).all()
        and np.isin(soft, (0, 1)).all()
        and force.min() >= 0
        and depth.min() >= 0
        and np.abs(normal_y).max() <= 1.0001,
        "Invalid or missing substep reports",
    )
    peaks = np.full((len(actors), len(actors), 2), -1.0)
    np.maximum.at(peaks, (a, b, soft), depth)
    pairs = {
        (actors[i], actors[j], ("rigid", "soft")[k]): peaks[i, j, k]
        for i, j, k in np.argwhere(peaks >= 0)
    }
    elbows = [names.index(f"Link4_{side}") for side in "LR"]
    metrics = verify_motion(links[:, elbows, 2].max(), pairs, set(names))
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    robot = lo < first
    require(
        not soft[~robot].any()
        and not robot[(step >= middle.start) & (step < middle.stop)].any()
        and not robot[step >= withdrawal.start].any(),
        "Unexpected pad or robot contact during release",
    )
    table = hi == desk
    internal = ~robot & ~table
    initial = internal & (step < push1.start) & (hi - lo > 1)
    require(force[initial].sum() / HZ > 0.01, "No loaded self-contact in the starting coil")
    support = np.zeros((count, len(BODIES)))
    np.add.at(support, (step[table], lo[table] - first), force[table])
    require(
        (support[middle].mean(0) > 0.005).sum() >= 0.4 * len(BODIES)
        and support[rest].mean(0).min() > 0.005
        and abs(support[rest].sum(1).mean() - len(BODIES) * MASS * 9.81) < 0.25,
        "Not all strips are supported by the desk",
    )

    finger = np.array([FINGERS.get(n, (-1, -1)) for n in names])
    require(robot.any() and (finger[lo[robot]] >= 0).all(), "Expected distal finger contact only")
    pad = soft == 1
    i = step[pad]
    slat = hi[pad] - first
    side, digit = finger[lo[pad]].T
    points = rows[pad, 6:9]
    xyz = (points - ORIGIN) * 1000
    local = np.einsum("ij,ijk->ik", xyz - pos[i, slat], rot[i, slat])
    require(
        len(i)
        and (np.abs(local) <= np.array([SPAN, PITCH - GAP, THICK]) / 2 + 1).all()
        and norm(points - links[i, lo[pad], :3]).max() < 0.04
        and (local[:, 0] * (2 * side - 1)).min() > SPAN / 5,
        "Missing contact on the proper ends of the bamboo",
    )
    # Group substep impulses by commanded tick. Use the normal acting on the
    # bamboo to distinguish a push from simply resting on an elevated strip.
    tick = i // SUBSTEPS
    loads = np.zeros((count // SUBSTEPS, 2, 5))
    moments = np.zeros((len(loads), 2))
    forward = np.zeros_like(moments)
    weight = force[pad] / SUBSTEPS
    np.add.at(loads, (tick, side, digit), weight)
    np.add.at(moments, (tick, side), weight * xyz[:, 1])
    np.add.at(forward, (tick, side), weight * np.where(a[pad] < first, -1, 1) * normal_y[pad])
    metrics["self_contact_points"] = int(internal.sum())
    metrics["min_settled_support_n"] = float(support[rest].mean(0).min())
    for label, interval in (("push1", push1), ("push2", push2)):
        frames = slice(interval.start // SUBSTEPS, interval.stop // SUBSTEPS)
        total = loads[frames].sum(2)
        start = 0 if label == "push1" else middle.stop // SUBSTEPS
        onset = start + int(np.argmax(loads[start : frames.stop].sum((1, 2)) > 0))
        fingers = (loads[frames] > 0.002).all(0)
        require(
            total.min() > 0.05 and fingers.sum(1).min() >= 3,
            f"Missing sustained bilateral three-finger {label}",
        )
        track = moments[frames] / total
        require(
            (track[-1] - track[0]).min() > 120 and np.abs(np.diff(track, axis=1)).max() < 15,
            f"Hands did not {label} together",
        )
        active = (i >= interval.start) & (i < interval.stop)
        impulse = forward[frames].sum(0) * SUBSTEPS / HZ
        require(
            xyz[active, 2].min() > 20 and impulse.min() > 0.05,
            f"Hands must push the raised roll forward during {label}",
        )
        metrics[label] = {
            "first_pad_load_tick": onset + 1,
            "forward_impulse_ns": impulse.tolist(),
            "fingers": [[d for d, on in zip(DIGITS, mask) if on] for mask in fingers],
            "pad_travel_mm": (track[-1] - track[0]).tolist(),
            "mean_n": total.mean(0).tolist(),
            "min_n": total.min(0).tolist(),
            "mean_abs_imbalance_n": float(np.abs(total[:, 0] - total[:, 1]).mean()),
        }
    return metrics


def verify(
    *, poses, velocities, angles, links, names, contacts, masses, materials, phases, commands, steps
):
    names = tuple(names)
    phases = np.asarray(phases)
    count = len(phases) * SUBSTEPS
    n = len(BODIES)
    require(
        count > 0 and steps == count and len(names) == 66 and set(names) == reporting_names(),
        "Incomplete 480 Hz rollout or robot reporting",
    )
    for values, shape in (
        (poses, (count, n, 7)),
        (velocities, (count, n, 6)),
        (angles, (count, n - 1)),
        (links, (count, 66, 7)),
        (commands, (len(phases), 2, 28)),
        (masses, (n,)),
        (materials, (n, 3)),
    ):
        require(np.shape(values) == shape and np.isfinite(values).all(), "Invalid evidence array")
    require(
        np.allclose(masses, MASS)
        and np.allclose(materials, BAMBOO)
        and np.allclose(norm(poses[..., 3:]), 1, atol=1e-5)
        and np.allclose(norm(links[..., 3:]), 1, atol=1e-5),
        "Incorrect mass, friction or orientations",
    )
    push1 = as_steps(window(phases, "Push 1", 65))
    middle = as_steps(window(phases, "Mid hold", 30))
    push2 = as_steps(window(phases, "Push 2", 65))
    withdrawal = as_steps(window(phases, "Withdraw", 30))
    settle = window(phases, "Settle", 2 * HZ // SUBSTEPS)
    rest = as_steps(settle)
    require(
        push1.stop < middle.start < middle.stop < push2.start
        and push2.stop < withdrawal.start
        and withdrawal.stop == rest.start
        and rest.stop == count
        and np.allclose(commands[settle], commands[0])
        and all(
            np.ptp(commands[phases == phase, :, :7], axis=0).max(1).min() > 0.1
            for phase in ("Push 1", "Push 2")
        )
        and np.abs(np.diff(commands, axis=0)).max() * HZ / SUBSTEPS < 2.0,
        "Invalid phase order, robot targets or home hold",
    )
    rot = Rotation.from_quat(poses[..., 3:].reshape(-1, 4)).as_matrix().reshape(count, n, 3, 3)
    pos = (poses[..., :3] - ORIGIN) * 1000
    chain = check_chain(pos, rot, angles, push1, middle, push2)
    result = check_contacts(
        contacts, names, links, pos, rot, push1, middle, push2, withdrawal, rest
    )
    active = np.zeros(count, bool)
    active[push1] = active[push2] = True
    for i, side in enumerate(SIDES):
        hand = links[:, names.index(side + "_hand_base_link")]
        require(
            all(hand[w.stop - 1, 1] - hand[w.start, 1] > 0.12 for w in (push1, push2)),
            "Palm did not follow the roll",
        )
        verify_hand_posture(hand[:, 3:], side)
        # Mirrored horizontal push. Thumbs point towards the centre of the mat.
        result[side] = verify_hand_posture(
            hand[:, 3:],
            side,
            active,
            tool_axes=(1 - 2 * i) * rot[:, 0, :, 0],
            min_down=0.85,
            min_web_cos=0.85,
            max_pitch_deg=2,
        )
        tips = [names.index(side + "_" + d + "_DIP_Link") for d in DIGITS]
        require(
            links[middle, :, 2][:, tips].min() > ORIGIN[2] + 0.09,
            "Both hands must lift clear of the remaining roll",
        )
        require(
            links[rest, :, 2][:, tips].min() > ORIGIN[2] + 0.1
            and np.ptp(links[rest, :, :3][:, tips], axis=0).max() < 0.002,
            "Hands did not withdraw and settle",
        )

    # Allow the last binding to settle as the hands retract. The entire
    # subsequent stationary hold must be flat and supported, without fingers.
    held = check_flat(pos[rest], rot[rest], angles[rest])
    drift = norm(pos[rest] - pos[rest.start]).max()
    require(
        drift < 1
        and norm(velocities[rest, :, :3]).max() < 0.01
        and norm(velocities[rest, :, 3:]).max() < 0.75,
        "Mat did not come to rest",
    )
    return {
        **result,
        **chain,
        "ticks": len(phases),
        "steps": count,
        "push1_steps": [push1.start + 1, push1.stop],
        "mid_steps": [middle.start + 1, middle.stop],
        "push2_steps": [push2.start + 1, push2.stop],
        "hold_steps": [rest.start + 1, rest.stop],
        "hold_s": (rest.stop - rest.start) / HZ,
        "hold_drift_mm": float(drift),
        "settled": held,
    }


def verify_mt(
    *,
    result,
    ticks,
    steps,
    sensor_ticks,
    targets,
    regions,
    depth_mm,
    marker_mm,
    pressure,
    matrix_error,
    surface_error_mm,
    scale_mm,
):
    """Check paired 60 Hz MT readings against the actual PhysX work windows."""
    n = result["ticks"]
    expected = np.arange(1, n + 1)
    require(
        np.array_equal(ticks, expected)
        and np.array_equal(steps, expected * SUBSTEPS)
        and np.array_equal(sensor_ticks, np.column_stack((expected, expected)))
        and np.array_equal(scale_mm, [0, 4]),
        "MT timing or depth scale mismatch",
    )
    objects = ["/World/Objects/" + name for name in BODIES]
    require(
        np.shape(targets) == (n, 2, len(BODIES)) and (np.asarray(targets) == objects).all(),
        "Wrong moving MT target",
    )
    for values, shape in (
        (depth_mm, (n, 2, 5)),
        (marker_mm, (n, 2, 5)),
        (pressure, (n, 2, 451)),
        (matrix_error, (n,)),
        (surface_error_mm, (n,)),
    ):
        require(
            np.shape(values) == shape and np.isfinite(values).all() and np.min(values) >= 0,
            "Invalid MT evidence",
        )
    require(
        np.max(matrix_error) < 2e-6 and np.max(surface_error_mm) < 0.001,
        "Displayed links or tactile vertices out of sync",
    )
    labels = np.asarray(regions)
    require(labels.shape == (2, 451), "Missing MT regions")
    tips = np.zeros_like(depth_mm)
    for i in range(2):
        for j, digit in enumerate(DIGITS):
            region = labels[i] == digit + "_tip"
            require(region.any(), "Missing pressure channels for " + digit)
            tips[:, i, j] = pressure[:, i][:, region].max(axis=1)
    start, stop = result["mid_steps"]
    held = ((steps >= start) & (steps <= stop)) | (steps >= result["hold_steps"][0])
    require(
        not depth_mm[held].any() and not pressure[held].any() and not marker_mm[held].any(),
        "MT contact after withdrawal",
    )
    metrics = {
        "lag_ticks": 0,
        "scale_mm": [0, 4],
        "samples": n,
        "matrix_error": float(np.max(matrix_error)),
        "surface_error_mm": float(np.max(surface_error_mm)),
    }
    for label, key in (("push1", "push1_steps"), ("push2", "push2_steps")):
        start, stop = result[key]
        active = (steps >= start) & (steps <= stop)
        require(active.any() and stop <= steps[-1], "Missing MT working samples")
        # Check sample contents as well as timestamps. The first responding
        # pad on either hand must coincide with the first loaded control tick.
        begin = 0 if label == "push1" else result["mid_steps"][1] // SUBSTEPS
        onset = begin + int(np.argmax(depth_mm[begin : stop // SUBSTEPS].max((1, 2)) > 0))
        require(onset + 1 == result[label]["first_pad_load_tick"], f"MT onset mismatch in {label}")
        interval = metrics[label] = {"ticks": int(active.sum()), "first_depth_tick": onset + 1}
        for i, side in enumerate(SIDES):
            depth = depth_mm[active, i]
            values = tips[active, i]
            live = (depth > 0.15) & (values > 0) & (marker_mm[active, i] > 0)
            loaded = result[label]["fingers"][i]
            common = [j for j, d in enumerate(DIGITS) if d in loaded and live[:, j].all()]
            require(
                len(common) >= 3,
                f"Missing sustained three-finger depth, marker displacement and pressure on {side} during {label}",
            )
            interval[side] = {
                "fingers": [DIGITS[j] for j in common],
                "min_fingers": int(live.sum(1).min()),
                "min_depth_mm": float(depth[:, common].min()),
                "peak_depth_mm": float(depth.max()),
                "peak_marker_mm": float(marker_mm[active, i].max()),
                "min_tip_pressure": float(values[:, common].min()),
                "peak_tip_pressure": float(values.max()),
            }
    return metrics
