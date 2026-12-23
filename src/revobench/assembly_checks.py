"""Physical checks for a complete 60 Hz assembly skill in the native viewer.

Observations precede each command. Final poses are measured after the last
physics substep. All poses use metres and xyzw quaternions.
"""

import numpy as np
from scipy.spatial.transform import Rotation

# Objects in the private stage are ordered nut, gear60, gear40, gear20, plug.
_TARGET = (0, 2, 4)
_CENTERS_MM = np.array([[-213, 622], [-76, 622], [24, 622], [84, 622], [205, 622]])
_SPEED = np.repeat([6.2832, 10.0], [7, 21])
_RIGHT = np.repeat([1, 2, 3, 30], [142, 82, 104, 93])
_NUT = np.repeat(
    [1, 2, 3, 9, *range(10, 25), 9, *range(25, 42), 60],
    [178, 82, 144, 101, *([45] * 15), 49, *([45] * 17), 120],
)
# One row per complete stroke. The 49 frame vertical shift is unloaded.
_STROKES = np.r_[505:1180, 1229:1994].reshape(32, 45)


def _array(value, shape, label):
    array = np.asarray(value, dtype=float)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Expected finite {label} with shape {shape}")
    return array


def placement(index, final_poses):
    """Check final placement or recheck a prior station after a later skill."""
    if index not in (0, 1, 2):
        raise ValueError("Unknown assembly station")
    target = _TARGET[index]
    poses = _array(final_poses, (5, 7), "final poses")
    angles = Rotation.from_quat(poses[:, 3:]).as_euler("xyz", degrees=True)
    centers = np.linalg.norm(poses[:, :2] * 1000 - _CENTERS_MM, axis=1)
    base = poses[:, 2] * 1000 - 834.5
    tilt = np.linalg.norm(angles[target, :2])
    result = {
        "final_center_error_mm": float(centers[target]),
        "final_base_height_mm": float(base[target]),
        "tilt_deg": float(tilt),
    }
    if index == 0:
        seated = 0 <= base[0] < 40
    elif index == 1:
        # Each adjacent pair must be half a tooth out of phase.
        phase = angles[1:4, 2] * [60, 40, 20]
        error = (phase[[0, 2]] + phase[1]) % 360 - 180
        result.update(
            tooth_phase_error_deg=error.tolist(),
            shaft_errors_mm=centers[1:4].tolist(),
            gear_base_heights_mm=base[1:4].tolist(),
        )
        seated = (
            abs(error).max() < 60
            and centers[1:4].max() < 1
            and abs(base[1:4]).max() < 0.5
        )
    else:
        result["yaw_error_deg"] = float(angles[4, 2])
        seated = abs(base[4]) < 0.5 and abs(angles[4, 2]) < 3
    result["passed"] = bool(centers[target] < 1 and tilt < 3 and seated)
    return result


def _follow(state):
    # 7 arm, 5 thumb, then four joints per finger (MPR, MCP, PIP, DIP).
    fingers = np.rad2deg(state[_STROKES, 16:].reshape(32, 45, 3, 4))
    sway = np.ptp(fingers[:, :, 0, 0], axis=1)
    curl = fingers[:, :, :, 2]
    span = np.ptp(curl, axis=1)
    peak = curl.argmax(axis=1)
    return {
        "finger_order": ["middle", "ring", "little"],
        "middle_sway_deg": float(np.median(sway)),
        "median_pip_excursion_deg": np.median(span, axis=0).tolist(),
        "median_pip_peak_frame": np.median(peak, axis=0).tolist(),
        "every_stroke_passed": bool(
            (sway > 5).all()
            and (span > 2).all()
            and (np.diff(span, axis=1) < 0).all()
            and (np.diff(peak, axis=1) > 0).all()
        ),
    }


def _thread(yaw, height, start):
    turns = (yaw[start] - yaw[start:]) / (2 * np.pi)
    down = height[start] - height[-1]
    sustained = np.flatnonzero(np.minimum.accumulate(turns[::-1])[::-1] >= 2.5)
    error = down - 4 * turns[-1]
    return {
        "start_frame": start,
        "seconds_for_2_5_turns": float(sustained[0] / 60) if sustained.size else None,
        "clockwise_turns_after_lead_in": float(turns[-1]),
        "advance_after_lead_in_mm": float(down),
        "lead_mm_per_turn": float(down / turns[-1]) if turns[-1] > 0 else None,
        "lead_error_mm": float(error),
        "passed": bool(turns[-1] >= 2.5 and abs(error) < 1),
    }


def _threading(d, final, pads):
    nut = np.vstack((d["objects"][:, 0], final))
    yaw = np.unwrap(Rotation.from_quat(nut[:, 3:]).as_euler("xyz")[:, 2])
    height = nut[:, 2] * 1000
    first = _thread(yaw, height, 505)
    late = _thread(yaw, height, 1278)
    wrist = d["wrist"]
    orientation = Rotation.from_quat(wrist[:, 3:])

    def rotation_span(start, end):
        relative = orientation[start:end] * orientation[start].inv()
        return float(np.rad2deg(relative.magnitude().max()))

    seat_turn = np.rad2deg(np.ptp(yaw[260:506]))
    seat_wrist = rotation_span(260, 404)
    shift_turn = np.rad2deg(np.ptp(yaw[1180:1229]))
    span = rotation_span(505, 1994)
    contact = d["mt"].any(1) | d["normal"].any(1)
    handoff = contact[404:505].sum()
    shift = contact[1180:1229].sum()
    bursts = ((505, 1180), (1229, 1994))
    arm_span = max(np.ptp(d["command"][a:b, :7], axis=0).max() for a, b in bursts)
    translation = max(
        np.linalg.norm(wrist[a:b, :3] - wrist[a, :3], axis=1).max() for a, b in bursts
    )
    # During the drive the middle finger cannot replace the index.
    forces = d["normal"][_STROKES]
    loaded = (forces[:, :, :2] > 0.05).all(2)
    paired = pads[_STROKES, :2].all(2)
    coverage = paired[:, 12:24].mean(1).min()
    starts = _STROKES[:, 0]
    advance = np.rad2deg(yaw[starts] - yaw[starts + 45])
    follow = _follow(d["state"])
    return {
        "from_roll_start": first,
        "from_frame_1278": late,
        "rolls": 32,
        "rolls_per_burst": [15, 17],
        "roll_length": 45,
        "seat_nut_yaw_range_deg": float(seat_turn),
        "seat_peak_wrist_rotation_deg": seat_wrist,
        "handoff_contact_frames": int(handoff),
        "handoff_wrist_rotation_deg": float(
            np.rad2deg((orientation[505] * orientation[404].inv()).magnitude())
        ),
        "shift_frames": 49,
        "shift_wrist_down_mm": float((wrist[1180, 2] - wrist[1229, 2]) * 1000),
        "shift_nut_yaw_range_deg": float(shift_turn),
        "shift_contact_frames": int(shift),
        "wrist_rotation_including_shift_deg": span,
        "roll_arm_command_span_rad": float(arm_span),
        "min_roll_drive_opposition_fraction": float(coverage),
        "roll_thumb_index_loaded_frames": int(loaded.sum()),
        "roll_opposed_frames": int(paired.sum()),
        "roll_min_clockwise_deg": float(advance.min()),
        "roll_peak_normal_N": forces.max((0, 1)).tolist(),
        "roll_peak_wrist_translation_mm": float(1000 * translation),
        "roll_peak_wrist_rotation_deg": max(rotation_span(a, b) for a, b in bursts),
        "follow_motion": follow,
        "threading_passed": bool(
            first["passed"]
            and late["passed"]
            and seat_turn < 3
            and seat_wrist < 2
            and not handoff
            and shift_turn < 1
            and not shift
            and span < 2
            and arm_span == 0
            and coverage >= 0.95
            and paired.sum() >= 0.95 * loaded.sum()
            and advance.min() > 0
            and follow["every_stroke_passed"]
        ),
    }


def evaluate(index, trace, final_poses):
    """Check one complete skill using pre-command samples and the measured endpoint."""
    result = placement(index, final_poses)
    result["placement_passed"] = result.pop("passed")
    phase = _NUT if index == 0 else _RIGHT
    n = len(phase)
    shapes = {
        "objects": (5, 7),
        "wrist": (7,),
        "phase": (),
        "state": (28,),
        "command": (28,),
        "mt": (451,),
        "normal": (3,),
        "near": (3,),
    }
    d = {k: _array(trace.get(k), (n, *s), k) for k, s in shapes.items()}
    if not np.array_equal(d["phase"], phase):
        return {**result, "passed": False, "reason": "Incorrect assembly phases"}
    target = _TARGET[index]
    xyz = d["objects"][:, target, :3] * 1000
    final = np.asarray(final_poses, dtype=float)[target]
    drift = np.linalg.norm(xyz[-30:] - 1000 * final[:3], axis=1).max()
    lift = xyz[:, 2].max() - xyz[0, 2]
    # Thumb, index and middle distal MT channels. A solver impulse alone
    # cannot stand in for contact near the calibrated pressure points.
    mt = d["mt"]
    sensed = np.column_stack(
        [mt[:, i:j].max(1) > 0.001 for i, j in ((73, 104), (161, 182), (0, 21))]
    )
    pads = sensed & (d["normal"] > 0.05) & (d["near"] > 0.05)
    carry = phase == 2
    opposed = pads[carry, 0] & pads[carry, 1:].any(1)
    touched = (mt.max(1) > 0).sum()
    released = not mt[-20:].any()
    peaks = {
        k: float((np.abs(np.diff(d[k], axis=0)) * 60 / _SPEED).max())
        for k in ("command", "state")
    }
    if index == 0:
        result.update(_threading(d, final, pads))
    result.update(
        frames=n,
        seconds=n / 60,
        hand="left" if index == 0 else "right",
        carry_frames=int(carry.sum()),
        carry_opposition_frames=int(opposed.sum()),
        carry_median_thumb_normal_N=float(np.median(d["normal"][carry, 0])),
        peak_palm_mt=float(mt[:, 380:].max()),
        opposition_passed=bool(opposed.all()),
        touch_frames=int(touched),
        max_lift_mm=float(lift),
        max_drift_after_release_mm=float(drift),
        released=released,
        peak_speed_fraction=peaks,
        passed=bool(
            result["placement_passed"]
            and result.get("threading_passed", True)
            and opposed.all()
            and touched > 10
            and lift > 50
            and drift < 1
            and released
            and max(peaks.values()) <= 1 + 1e-5
        ),
    )
    return result
