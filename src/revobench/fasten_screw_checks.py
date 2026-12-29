"""Verify one continuous, loaded fastening stroke from PhysX substeps."""

import numpy as np

from .tabletop.safety import require

PITCH_MM = 6.0
ON_MM, HOLD_MM = 2.0, 1.0


def verify_drive(samples):
    """Angles are signed joint positions in radians, feed is positive down.

    The velocity target is *not* evidence of rotation. Check actual motion of
    both joints, contact on the socket flanks and depth on the same substep.
    """
    data = np.asarray(samples, dtype=float)
    require(
        data.ndim == 2 and data.shape[1] == 11 and len(data) > 1 and np.isfinite(data).all(),
        "Invalid drive evidence",
    )
    (step, motor, stroke, finger, flank, speed, spindle, screw, feed, insertion, offset) = data.T
    require(np.array_equal(step, np.arange(1, len(step) + 1)), "Missing drive substeps")
    active = np.flatnonzero(motor)
    require(
        len(active)
        and active[0] > 0
        and active[-1] < len(step) - 1
        and np.all(np.diff(active) == 1)
        and np.all(motor[active] == 1),
        "Expected one complete motor run",
    )
    # The command for each solve uses the previous fetch's switch position.
    require(
        stroke[active[0] - 1] >= ON_MM
        and np.all(stroke[active - 1] >= HOLD_MM)
        and np.all(finger[active] >= 0.25)
        and stroke[-1] < HOLD_MM,
        "Index finger did not hold and release the trigger",
    )
    require(
        np.all(insertion[active] >= 2.6) and np.all(offset[active] <= 1.25),
        "Bit outside the socket",
    )
    turns = -np.unwrap(screw) / (2 * np.pi)
    d_turn = np.diff(turns, prepend=turns[0])
    d_bit = -np.diff(np.unwrap(spindle), prepend=spindle[0]) / (2 * np.pi)
    d_feed = np.diff(feed, prepend=feed[0])
    require(
        abs(turns[0]) < 0.01 and abs(feed[0]) < 0.25 and np.max(abs(feed - turns * PITCH_MM)) < 1.0,
        "Depth does not follow the six-millimetre lead",
    )
    require(
        np.all(speed[active] < -3)
        and np.all(d_bit[active] > 0)
        and np.minimum(d_turn, 0).sum() > -0.02,
        "Spindle or screw reversed or stalled",
    )
    require(
        turns[-1] >= 3.85 and 23 <= feed[-1] <= 24.1 and abs(d_bit[active].sum() - turns[-1]) < 0.2,
        "Unseated screw or slipping bit",
    )
    # Allow backlash at engagement and elastic rebound under thrust. A late
    # depth jump cannot buy credit for turns made earlier without feed.
    loaded = (flank >= 0.25) & (stroke >= HOLD_MM)
    joint = active[loaded[active] & (d_turn[active] > 0) & (d_feed[active] > 0)]
    coupled_turns = np.minimum(d_turn[joint], d_bit[joint]).sum()
    coupled_feed = np.minimum(d_feed[joint], 1.5 * PITCH_MM * d_turn[joint]).sum()
    require(
        len(joint) >= 0.95 * len(active) and coupled_turns >= 3.6 and coupled_feed >= 21.5,
        "Insufficient simultaneous trigger, socket load, rotation and feed",
    )
    # Do not bridge a loss of mesh, even if most of the run was valid.
    require(
        np.max(np.diff(np.r_[active[0] - 1, active[loaded[active]], active[-1] + 1])) <= 8,
        "Lost bit engagement",
    )
    require(
        joint[0] - active[0] <= 24
        and active[-1] - joint[-1] <= 7
        and np.max(np.diff(joint), initial=0) <= 8,
        "Interrupted rotation or feed after initial backlash",
    )
    return {
        "motor_steps": len(active),
        "coupled_steps": len(joint),
        "coupled_turns": float(coupled_turns),
        "coupled_feed_mm": float(coupled_feed),
        "screw_turns": float(turns[-1]),
        "feed_mm": float(feed[-1]),
        "min_insertion_mm": float(insertion[active].min()),
    }
