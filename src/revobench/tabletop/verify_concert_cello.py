"""Offline audit of the full solver trace, including the quiet start and release."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .concert_cello import DIGITS
from .concert_cello_audio import HZ, export, measure
from .concert_cello_motion import (
    ANCHOR,
    COURSES,
    FRAME,
    LEAD,
    NOTES,
    OPEN,
    PIN,
    SPAN,
    STRINGS,
    TICKS,
)
from .safety import require, verify_hand_posture, verify_motion


def audit_stage(stage):
    """Check the actual simulation layer, including all incoming bow joints."""
    from pxr import UsdPhysics

    scene = stage.GetPrimAtPath("/Physics")
    if scene:
        require(
            scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ
            and scene.GetAttribute("physxScene:solverType").Get() == "TGS"
            and scene.GetAttribute("physxScene:enableGPUDynamics").Get() is False,
            "Expected 480 Hz CPU TGS",
        )
    bow = stage.GetPrimAtPath("/Objects/cello_bow")
    require(
        bow
        and bow.GetAttribute("physics:rigidBodyEnabled").Get()
        and not bow.GetAttribute("physics:kinematicEnabled").Get()
        and not bow.GetAttribute("physxRigidBody:disableGravity").Get()
        and bow.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0,
        "Bow must be a free dynamic body",
    )
    for shape in bow.GetChildren():
        require(
            shape.GetAttribute("physics:collisionEnabled").Get()
            and np.isclose(shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025)
            and shape.GetAttribute("physxCollision:restOffset").Get() == 0,
            "Invalid bow collision",
        )
    for name, expected in (
        ("frog", (0.95, 0.85, 0)),
        ("leather", (0.95, 0.85, 0)),
        ("hair", (0.35, 0.28, 0)),
    ):
        binding = bow.GetChild(name).GetRelationship("material:binding:physics").GetTargets()
        require(len(binding) == 1, "Missing contact material")
        mat = stage.GetPrimAtPath(binding[0])
        values = [
            mat.GetAttribute("physics:" + key).Get()
            for key in ("staticFriction", "dynamicFriction", "restitution")
        ]
        require(np.allclose(values, expected), f"Wrong friction on {name}")
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for relation in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                require(
                    not any(path.HasPrefix(bow.GetPath()) for path in relation.GetTargets()),
                    "Joint attached to bow",
                )
    socket = stage.GetPrimAtPath("/Socket")
    require(
        socket
        and UsdPhysics.Joint(socket).GetBody1Rel().GetTargets()
        == [stage.GetPrimAtPath("/Objects/cello").GetPath()],
        "Missing endpin joint",
    )
    for axis in ("rotX", "rotY"):
        drive = UsdPhysics.DriveAPI.Get(socket, axis)
        require(
            drive
            and drive.GetTargetPositionAttr().Get() == 0
            and drive.GetTargetVelocityAttr().Get() == 0
            and drive.GetStiffnessAttr().Get() > 0
            and drive.GetDampingAttr().Get() > 0,
            "Active or unsupported endpin",
        )
    for axis in ("transX", "transY", "transZ", "rotZ"):
        limit = UsdPhysics.LimitAPI.Get(socket, axis)
        require(
            limit and limit.GetLowAttr().Get() > limit.GetHighAttr().Get(), "Unlocked socket axis"
        )


def contact_audit(links, names, contacts):
    robot = frozenset(names)
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    depths = {}
    grip = np.zeros((len(links), 5))
    support = np.zeros(len(links))
    stopped = np.zeros((len(links), 5))
    for step, a, b, ca, cb, soft, force, depth, *_ in contacts:
        if b in robot or (b == "cello_bow" and a == "cello") or (a == "socket" and b == "cello"):
            a, b, ca, cb = b, a, cb, ca
        key = (a, b, "soft" if soft else "rigid")
        depths[key] = max(depths.get(key, 0.0), float(depth))
        if a in robot:
            parts = a.split("_")
            if a == "left_thumb_DIP_Link" and b == "cello" and cb == "neck":
                support[step] += force
            elif (
                a.startswith("left_")
                and a.endswith("_DIP_Link")
                and b == "cello"
                and cb.startswith("string_")
            ):
                if soft:
                    stopped[step, DIGITS.index(parts[1])] += force
            elif (
                a.startswith("right_")
                and b == "cello_bow"
                and cb in ("leather", "frog", "ferrule", "pearl")
            ):
                if cb == "frog" or parts[1] != "thumb":
                    grip[step, DIGITS.index(parts[1])] += force
            else:
                raise RuntimeError(f"Forbidden robot collision {a} / {b} ({cb})")
        elif a == "cello_bow":
            require(b == "cello" and ca == "hair" and cb.startswith("string_"), "Bow hit obstacle")
        else:
            require(
                a == "cello" and ca == "steel_pin" and cb == "socket",
                "Unexpected instrument collision",
            )
    result = verify_motion(elbow, depths, robot, worktops=("floor", "pad", "desk", "socket"))
    require((support > 0.01).all(), "Thumb lost neck support")
    require(
        (grip[:, 0] > 0.01).all()
        and ((grip > 0.01).sum(1) >= 3).all()
        and ((grip > 0.01).mean(0) > 0.95).all(),
        "Lost bow grip",
    )
    require(
        ((stopped[:, 1:] > 0.005).sum(0) > HZ // 4).all(), "Missing one or more stopping fingers"
    )
    result.update(
        thumb_support_fraction=float((support > 0.01).mean()),
        bow_grip_fraction=((grip > 0.01).mean(0)).tolist(),
        bow_grip_mean_N=grip.mean(0).tolist(),
        stopping_pad_steps=(stopped[:, 1:] > 0.005).sum(0).tolist(),
    )
    return result


def posture(links, names, poses):
    body, bow = [Rotation.from_quat(p[:, 3:]).as_matrix() for p in poses.transpose(1, 0, 2)]
    hand = links[:, names.index("right_hand_base_link")]
    left = links[:, names.index("left_hand_base_link")]
    report = {
        "right": verify_hand_posture(
            hand[:, 3:], "right", tool_axes=bow[:, :, 1], min_down=0.8, min_web_cos=0.85
        ),
        "left": verify_hand_posture(left[:, 3:], "left", tool_axes=body[:, :, 2], min_web_cos=0.9),
    }
    world_to_hand = Rotation.from_quat(hand[:, 3:]).as_matrix().transpose(0, 2, 1)
    local = (world_to_hand @ (poses[:, 1, :3] - hand[:, :3])[..., None])[..., 0] * 1000
    slip = np.linalg.norm(local - local[0], axis=1).max()
    angle = world_to_hand @ bow
    turn = np.rad2deg(Rotation.from_matrix(angle @ angle[0].T).magnitude()).max()
    require(
        slip < 4 and turn < 12 and (abs(local - [24, 3, 117]) < [7, 8, 8]).all(),
        "Frog outside knuckle arc",
    )
    pin = np.linalg.norm(poses[:, 0, :3] * 1000 + body @ PIN - ANCHOR, axis=1)
    tilt = np.rad2deg(Rotation.from_matrix(body @ FRAME.T).magnitude())
    require(pin.max() < 0.5 and 0 < np.ptp(tilt) and tilt.max() < 1, "Endpin displacement")
    report.update(
        grip_drift_mm=float(slip),
        grip_rotation_deg=float(turn),
        pin_drift_mm=float(pin.max()),
        tilt_peak_deg=float(tilt.max()),
        tilt_range_deg=float(np.ptp(tilt)),
    )
    return report


def tactile(mt, pressure, mt_steps):
    require(
        mt.shape == (TICKS, 2, 5, 3)
        and pressure.shape == (TICKS, 2, 451)
        and np.array_equal(mt_steps, np.arange(1, TICKS + 1) * 8),
        "Missing or delayed MT samples",
    )
    require(
        np.isfinite(mt).all() and np.isfinite(pressure).all() and (pressure.max(2) > 0).all(),
        "Invalid pressure",
    )
    active = ((mt > 0).all(3) & (mt[:, :, :, 0] > 0.15)).sum(2)
    require(
        (active >= 3).all(), f"Fewer than three tactile digits at frame {np.argmin(active.min(1))}"
    )
    return {
        "frames": TICKS,
        "delay_frames": 0,
        "min_digits": active.min(0).tolist(),
        "max_depth_mm": mt[:, :, :, 0].max((0, 2)).tolist(),
        "max_marker_mm": mt[:, :, :, 1].max((0, 2)).tolist(),
        "pressure_peak": pressure.max((0, 2)).tolist(),
    }


def performance(data):
    f = data["force_N"]
    v = data["speed_m_s"]
    z = data["point_mm"][:, :, 2]
    pressed = data["stop_N"] > 0.005
    on = f > 0.02
    sounding = on & (abs(v) > 0.015)
    require(
        on.any(1).mean() > 0.9 and (sounding.sum(0) > HZ * 0.25).all(),
        "Insufficient contact across four strings",
    )
    require(((z[on] > 20) & (z[on] < 105)).all(), "Hair outside speaking zone")
    require(v[on].min() < -0.12 and v[on].max() > 0.12, "Missing push or pull")
    # Compare the settled part of each sixteenth to the pitch target. The
    # audio renderer consumes the entire signal, including every transition.
    beat = (np.arange(1, len(f) + 1) / 8 - LEAD) / SPAN
    notes = []
    stopped = correct = hits = total = 0
    errors = []
    for j, (midi, k) in enumerate(zip(NOTES, COURSES, strict=True)):
        core = (beat >= j + 0.15) & (beat < j + 0.85)
        heard = core & on[:, k]
        fraction = heard.sum() / core.sum()
        require(fraction > 0.65, f"Missed string at note {j}")
        dominance = f[core, k].sum() / f[core].sum()
        require(dominance > 0.95, f"Extra string sounding at note {j}")
        target = 440 * 2.0 ** ((int(midi) - 69) / 12)
        cents = 1200 * np.log2(data["frequency_hz"][heard, k] / target)
        median = float(np.median(cents))
        accuracy = float(np.mean(abs(cents) < 15))
        require(abs(median) < 12 and accuracy > 0.95, f"Out of tune at note {j}")
        speed = float(np.median(v[heard, k]))
        require(abs(speed) > 0.02, f"Static hair at note {j}")
        if midi != OPEN[k]:
            total += int(heard.sum())
            stopped += int(pressed[heard, k].sum())
        hits += len(cents)
        correct += int((abs(cents) < 15).sum())
        errors.extend(abs(cents))
        notes.append(
            {
                "index": j,
                "string": STRINGS[k],
                "target_midi": int(midi),
                "contact_fraction": float(fraction),
                "force_share": float(dominance),
                "stop_mm": float(np.median(data["stop_mm"][heard, k])),
                "median_cents": median,
                "accuracy": accuracy,
                "speed_m_s": speed,
                "force_N": float(np.median(f[heard, k])),
            }
        )
    require(stopped / total > 0.99, "Incomplete fingering")
    return {
        "contact_fraction": float(on.any(1).mean()),
        "sounding_steps": sounding.sum(0).tolist(),
        "down_steps": int((sounding & (v > 0)).sum()),
        "up_steps": int((sounding & (v < 0)).sum()),
        "speed_range_m_s": [float(v[on].min()), float(v[on].max())],
        "normal_mean_N": float(f.sum(1).mean()),
        "normal_peak_N": float(f.max()),
        "bridge_distance_mm": [float(z[on].min()), float(z[on].max())],
        "stop_coverage": stopped / total,
        "within_15_cents": correct / hits,
        "mean_abs_cents": float(np.mean(errors)),
        "max_abs_cents": float(np.max(errors)),
        "notes": notes,
    }


def verify(
    links,
    names,
    poses,
    contacts,
    masses,
    targets,
    *,
    mt=None,
    pressure=None,
    mt_steps=None,
    output=None,
    sample_dir=None,
):
    """Verify physical evidence. The offline review also requires native MT."""
    steps = TICKS * 8
    names = list(names)
    require(
        len(set(names)) == len(names) == 66
        and links.shape == (steps, 66, 7)
        and poses.shape == (steps, 2, 7)
        and targets.shape == (TICKS, 2, 28)
        and np.allclose(masses, [3.15, 0.082]),
        "Unexpected scene or trajectory",
    )
    for arr in (
        links,
        poses,
        targets,
        contacts["point"],
        contacts["normal"],
        contacts["depth"],
        contacts["force"],
    ):
        require(np.isfinite(arr).all(), "Non-finite trace")
    for arr in (links, poses):
        require(
            np.allclose(np.linalg.norm(arr[:, :, 3:], axis=2), 1, atol=1e-5), "Invalid orientations"
        )
    require(
        len(contacts) > 0
        and (contacts["force"] >= 0).all()
        and (contacts["step"] >= 0).all()
        and (contacts["step"] < steps).all(),
        "Invalid solver events",
    )
    result = {
        "steps": steps,
        "seconds": steps / HZ,
        "ticks": TICKS,
        "hz": HZ,
        "safety": contact_audit(links, names, contacts),
        "posture": posture(links, names, poses),
    }
    data = measure(poses, contacts)
    result["music"] = performance(data)
    if mt is not None:
        result["mt"] = tactile(mt, pressure, mt_steps)
    if output is not None:
        require("mt" in result, "Review requires synchronized MT")
        export(data, output, sample_dir)
        (Path(output) / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--samples", type=Path, help="Optional local CC0 Solo Cello directory")
    options = parser.parse_args()
    from pxr import Usd

    model = Path(__file__).parents[1] / "models" / "concert_cello_physics.usdc"
    audit_stage(Usd.Stage.Open(str(model)))
    with np.load(options.trace, allow_pickle=False) as trace:
        result = verify(**trace, output=options.trace.parent, sample_dir=options.samples)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
