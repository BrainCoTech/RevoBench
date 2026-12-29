"""Verify the measured 480 Hz stream, with no Kit dependency or scheduled audio."""

import json
import wave
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .drumkit_audio import SAMPLE_RATE, DetectedStickImpact, synthesize
from .drumkit_motion import (
    BODIES,
    DIGITS,
    GRIP,
    HZ,
    KIT,
    LEVER,
    PIECES,
    RATE,
    SIDES,
    STICKS,
    SUBSTEPS,
    TICKS,
    TIP,
    adjust,
    plan,
    strokes,
)
from .safety import require, verify_hand_posture, verify_motion

WAV = "drumkit_rock_groove.wav"


def pack(contacts):
    """Dictionary encode actor/collider paths, preserving all reported points."""
    keys = {}
    values = np.empty((len(contacts), 10))
    for i, row in enumerate(contacts):
        values[i] = (row[0], keys.setdefault(row[1:6], len(keys)), *row[6:])
    return {"pairs": np.asarray(list(keys)), "contacts": values}


def _local_point(pose, point):
    return Rotation.from_quat(pose[3:]).inv().apply(point - pose[:3])


def _world_point(poses, point):
    return Rotation.from_quat(poses[:, 3:]).apply(point) + poses[:, :3]


def detect(poses, pairs, contacts):
    """Group contiguous olive contacts, independent of the commanded rhythm.

    Track the *same material point* of the skin or bow in its moving frame to
    distinguish a real local deflection from a stick grazing a stationary rim.
    """
    groups = {}
    for key, (a, b, ca, cb, kind) in enumerate(pairs):
        if b in STICKS:
            a, b, ca, cb = b, a, cb, ca
        if a not in STICKS or b not in PIECES:
            continue
        require(
            ca == "olive"
            and (cb == "skin" if b in PIECES[:2] else cb.startswith("bow"))
            and kind == "rigid",
            "Shaft, hoop or hardware strike",
        )
        rows = contacts[(contacts[:, 1] == key) & (contacts[:, 2] > 0)]
        groups.setdefault((str(a), str(b)), []).extend(rows)
    impacts = []
    for (stick, piece), points in groups.items():
        if not points:
            continue
        body = poses[:, BODIES.index(piece)]
        tool = poses[:, STICKS.index(stick)]
        ordered = np.asarray(sorted(points, key=lambda r: r[0]))
        # Resolve a collision manifold once, including chatter during release.
        splits = np.flatnonzero(np.diff(ordered[:, 0]) > 0.025 * HZ) + 1
        for cluster in np.split(ordered, splits):
            k = int(cluster[0, 0])
            require(2 <= k < len(body) - 30, "Incomplete impact window")
            onset = cluster[cluster[:, 0] == k]
            impulse = float(onset[:, 2].sum())
            point = np.average(onset[:, 4:7], axis=0, weights=onset[:, 2])
            normal = np.average(onset[:, 7:10], axis=0, weights=onset[:, 2])
            normal /= np.linalg.norm(normal)
            if normal[2] < 0:
                normal = -normal
            local = _local_point(body[k - 1], point)
            tip = _local_point(tool[k - 1], point)
            require(
                abs(tip[2] - TIP) < 0.011 and np.linalg.norm(tip[:2]) < 0.007,
                "Reported point outside olive",
            )
            radius = float(np.linalg.norm(local[:2]) / KIT[piece][1])
            require(
                radius <= 1.001 and normal[2] > 0.75,
                "Invalid impact location or normal",
            )
            surf = _world_point(body[k - 2 : k + 30], local)
            incoming = _world_point(tool[k - 2 : k], tip) - surf[:2]
            speed = float((incoming[0] - incoming[1]) @ normal * HZ)
            travel = float(((surf[1] - surf[2:]) @ normal).max())
            require(
                speed > 0.005 and impulse > 1e-7 and travel > 1e-6,
                f"No measured approach or passive response on {piece} at {k}",
            )
            window = body[k - 1 : k + 30]
            orientation = Rotation.from_quat(window[:, 3:])
            if piece in PIECES[:2]:
                slide = orientation[0].inv().apply(window[0, :3] - window[:, :3])
                require(slide[:, 2].max() > 1e-6, "No prismatic response")
                stroke = (
                    "accent" if speed > 0.19 else "ghost" if speed < 0.10 else "hit"
                )
            else:
                swing = (orientation[0].inv() * orientation).as_rotvec()[:, :2]
                require(np.linalg.norm(swing, axis=1).max() > 1e-5, "No cymbal tilt")
                stroke = "crash" if piece == "crash" else "tip"
            impacts.append(
                DetectedStickImpact(
                    k, stick, piece, impulse, speed, radius, travel, stroke
                )
            )
    return sorted(impacts, key=lambda h: (h.step, h.stick))


def timing(impacts):
    expected = sorted(
        (tick * SUBSTEPS, STICKS[i], piece)
        for i in range(2)
        for tick, piece, _ in strokes(i)
    )
    remaining = list(impacts)
    errors = []
    for step, stick, piece in expected:
        match = min(
            (h for h in remaining if h.stick == stick and h.piece == piece),
            key=lambda h: abs(h.step + 1 - step),
            default=None,
        )
        if match and abs(match.step + 1 - step) <= 0.050 * HZ:
            remaining.remove(match)
            errors.append((match.step + 1 - step) * 1000 / HZ)
    require(
        len(errors) == len(expected) and not remaining,
        "Missed, late or unscored impact",
    )
    by_piece = {}
    for piece in PIECES:
        hits = [h for h in impacts if h.piece == piece]
        require(hits and all(h.response_m > 0 for h in hits), f"Silent {piece}")
        by_piece[piece] = {
            "count": len(hits),
            "max_response_mm": max(h.response_m for h in hits) * 1000,
            "max_speed_mps": max(h.normal_speed_mps for h in hits),
            "peak_onset_ns": max(h.normal_impulse_ns for h in hits),
        }
    return {
        "hits": len(errors),
        "expected": len(expected),
        "hit_rate": len(errors) / len(expected),
        "max_error_ms": float(np.max(np.abs(errors))),
        "mean_absolute_error_ms": float(np.mean(np.abs(errors))),
        "pieces": by_piece,
    }


def verify_mt(mt):
    """The native sensor samples the just-published eighth substep of each tick."""
    require(
        np.array_equal(mt["steps"], np.arange(1, TICKS + 1) * SUBSTEPS - 1),
        "Stale tactile frame",
    )
    require(
        tuple(mt["targets"]) == STICKS and np.max(mt["matrix_error"]) < 2e-6,
        "Tactile target or frame mismatch",
    )
    pressure, depth, marker = mt["pressure"], mt["depth_mm"], mt["marker_mm"]
    require(
        depth.shape == marker.shape == (TICKS, 2, 5)
        and pressure.shape == (TICKS, 2, 451)
        and all(
            np.isfinite(a).all() and np.min(a) >= 0 for a in (depth, marker, pressure)
        ),
        "Invalid tactile sample",
    )
    result = {"frames": TICKS, "max_matrix_error": float(np.max(mt["matrix_error"]))}
    for i, side in enumerate(SIDES):
        labels = mt["regions"][i]
        tips = np.stack(
            [pressure[:, i, labels == d + "_tip"].max(axis=1) for d in DIGITS], axis=1
        )
        live = (depth[:, i] > 0.15) & (marker[:, i] > 0.005) & (tips > 0)
        count = live.sum(1)
        require(count.min() >= 3, f"Lost multi-digit MT on {side}")
        result[side] = {
            "min_digits": int(count.min()),
            "peak_depth_mm": float(depth[:, i].max()),
            "peak_marker_mm": float(marker[:, i].max()),
            "peak_pressure": float(tips.max()),
            "peak_palm_taxel_pressure": float(pressure[:, i, labels == "palm"].max()),
        }
    return result


def verify_rig(stage):
    """Check the composed physics layer before accepting the first stroke."""
    from pxr import UsdPhysics, UsdShade

    for name in BODIES:
        body = stage.GetPrimAtPath("/" + name)
        require(
            body.HasAPI(UsdPhysics.RigidBodyAPI)
            and body.GetAttribute("physics:rigidBodyEnabled").Get()
            and body.GetAttribute("physics:kinematicEnabled").Get() is False
            and body.GetAttribute("physxRigidBody:disableGravity").Get() is False
            and body.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
            and "PhysxContactReportAPI"
            in body.GetMetadata("apiSchemas").GetAppliedItems()
            and body.GetAttribute("physxContactReport:threshold").Get() == 0,
            "Invalid rigid body " + name,
        )
        require(
            not any(
                a.Get() for a in body.GetAttributes() if "locked" in a.GetName().lower()
            ),
            "Locked rigid body axis",
        )
        for part in body.GetChildren():
            require(
                part.HasAPI(UsdPhysics.CollisionAPI)
                and abs(
                    part.GetAttribute("physxCollision:contactOffset").Get() - 0.00025
                )
                < 1e-9
                and part.GetAttribute("physxCollision:restOffset").Get() == 0,
                "Collider offset",
            )
            if name in STICKS:
                mat = (
                    UsdShade.MaterialBindingAPI(part)
                    .ComputeBoundMaterial("physics")[0]
                    .GetPrim()
                )
                coefficients = [
                    mat.GetAttribute("physics:" + key).Get()
                    for key in ("staticFriction", "dynamicFriction", "restitution")
                ]
                require(
                    np.allclose(
                        coefficients,
                        (0.95, 0.85, 0)
                        if part.GetName() == "grip"
                        else (0.25, 0.20, 0.40),
                    ),
                    "Wrong stick contact material",
                )
    supported = []
    for p in stage.Traverse():
        if not p.IsA(UsdPhysics.Joint):
            continue
        targets = [
            t
            for k in (0, 1)
            for t in p.GetRelationship(f"physics:body{k}").GetTargets()
        ]
        require(
            not any(t.pathString.split("/")[1] in STICKS for t in targets),
            "Stick joint",
        )
        if p.GetPath().pathString.startswith("/suspension/"):
            name = p.GetName()
            require(
                name in PIECES and list(map(str, targets)) == ["/" + name],
                "Invalid support joint",
            )
            supported.append(name)
            drum = name in PIECES[:2]
            require(
                p.GetTypeName()
                == ("PhysicsPrismaticJoint" if drum else "PhysicsJoint"),
                "Joint type",
            )
            require(p.GetAttribute("physics:jointEnabled").Get(), "Disabled joint")
            if drum:
                joint = UsdPhysics.PrismaticJoint(p)
                require(
                    joint.GetAxisAttr().Get() == "Z"
                    and joint.GetLowerLimitAttr().Get()
                    < 0
                    < joint.GetUpperLimitAttr().Get(),
                    "Invalid membrane travel",
                )
            else:
                for axis in ("transX", "transY", "transZ", "rotZ", "rotX", "rotY"):
                    limit = UsdPhysics.LimitAPI(p, axis)
                    low, high = limit.GetLowAttr().Get(), limit.GetHighAttr().Get()
                    free = axis in ("rotX", "rotY")
                    require(
                        limit and (low < 0 < high if free else low > high),
                        "Cymbal must tilt only around X and Y",
                    )
            axes = ("linear",) if drum else ("rotX", "rotY")
            require(
                {a for a in p.GetAppliedSchemas() if a.startswith("PhysicsDriveAPI:")}
                == {"PhysicsDriveAPI:" + a for a in axes},
                "Unexpected suspension drive",
            )
            for axis in axes:
                drive = UsdPhysics.DriveAPI(p, axis)
                require(
                    drive
                    and drive.GetTargetPositionAttr().Get() == 0
                    and drive.GetTargetVelocityAttr().Get() == 0
                    and drive.GetStiffnessAttr().Get() > 0
                    and drive.GetDampingAttr().Get() > 0,
                    "Non-passive support",
                )
    require(sorted(supported) == sorted(PIECES), "Incomplete suspension")


@lru_cache(maxsize=2)
def _hand_geometry(side):
    """Calibrate the pad and joint axes from the same robot as the solver."""
    from pxr import Usd, UsdGeom

    model = (
        Path(__file__).resolve().parents[1] / "models/tabletop_revotron_physics.usdc"
    )
    stage = Usd.Stage.Open(str(model))
    robot = stage.GetPrimAtPath("/revotron_bimanual")
    cache = UsdGeom.XformCache()

    def matrix(p):
        return np.asarray(cache.GetLocalToWorldTransform(p)).T

    base = robot.GetChild(side + "_hand_base_link")
    (pad,) = [
        p
        for p in Usd.PrimRange(base)
        if p.IsA(UsdGeom.Mesh) and f"/{side}_palm_rubber_link/" in str(p.GetPath())
    ]
    t = np.linalg.inv(matrix(base)) @ matrix(pad)
    vertices = 1000 * (
        np.asarray(pad.GetAttribute("points").Get()) @ t[:3, :3].T + t[:3, 3]
    )
    rest = {}
    for digit in DIGITS[1:]:
        prefix = f"{side}_{digit}_"
        parent = prefix + "MPR_Link"
        for part in ("MCP", "PIP", "DIP"):
            name = prefix + part
            child = name + "_Link"
            joint = robot.GetChild("joints").GetChild(name + "_joint")
            frame = joint.GetAttribute("physics:localRot1").Get()
            axis = joint.GetAttribute("physics:axis").Get() or "X"
            direction = Rotation.from_quat(
                [*frame.GetImaginary(), frame.GetReal()]
            ).as_matrix()[:, "XYZ".index(axis)]
            zero = np.deg2rad(
                joint.GetAttribute("state:angular:physics:position").Get()
            )
            rotation = (
                matrix(robot.GetChild(parent))[:3, :3].T
                @ matrix(robot.GetChild(child))[:3, :3]
            )
            rest[child] = (parent, Rotation.from_matrix(rotation), direction, zero)
            parent = child
    return vertices, rest


def _pad_distance(vertices, origin, axis):
    """Conservative upper bound from real surface vertices to the finite shank.

    Project onto the constant-radius part only. Work in mm, in chunks so the
    complete 480 Hz audit has bounded scratch memory.
    """
    distances = []
    vv = np.sum(vertices**2, axis=1)
    for k in range(0, len(origin), 128):
        o = origin[k : k + 128]
        u = axis[k : k + 128]
        along = u @ vertices.T - np.sum(o * u, axis=1)[:, None]
        z = np.clip(along, -149, 82)
        sq = (
            vv
            + np.sum(o * o, axis=1)[:, None]
            - 2 * (o @ vertices.T)
            + z * (z - 2 * along)
        )
        distances.append(np.sqrt(np.maximum(0, sq.min(1))))
    return np.concatenate(distances)


def verify_grasp(links, names, tool, side):
    """Recover the wrap from link measurements, independently of motor targets."""
    vertices, rest = _hand_geometry(side)
    hand = links[:, names.index(side + "_hand_base_link")]
    inv = Rotation.from_quat(hand[:, 3:]).inv()
    origin = inv.apply(tool[:, :3] - hand[:, :3]) * 1000
    axis = inv.apply(Rotation.from_quat(tool[:, 3:]).as_matrix()[:, :, 2])
    distance = _pad_distance(vertices, origin, axis)
    # Inscribed radius of the 24-sided, 16 mm handle.
    gap = np.maximum(distance - 8 * np.cos(np.pi / 24), 0)
    require(gap.max() <= 4, "Palm too far from handle on " + side)
    pivot = origin - 1000 * (LEVER - TIP) * axis
    drift = np.linalg.norm(pivot - 1000 * GRIP, axis=1)
    require(drift.max() < 8, "Handle slipped on " + side)

    def pose(name):
        return links[:, names.index(name)]

    def local(name):
        return inv.apply(pose(name)[:, :3] - hand[:, :3]) * 1000 - origin

    wrap = {}
    for digit in DIGITS[1:]:
        angles, offsets = [], []
        for part in ("MCP", "PIP", "DIP"):
            child = f"{side}_{digit}_{part}_Link"
            parent, neutral, direction, zero = rest[child]
            relative = Rotation.from_quat(
                pose(parent)[:, 3:]
            ).inv() * Rotation.from_quat(pose(child)[:, 3:])
            angles.append(zero + (neutral.inv() * relative).as_rotvec() @ direction)
            p = local(child)
            offsets.append(p[:, 0] - (p * axis).sum(1) * axis[:, 0])
        mcp, pip, dip = offsets
        flex = np.rad2deg(angles)
        total = flex.sum(0)
        # MCP above the handle, both interphalangeal joints curled underneath.
        require(
            (flex.min(1) >= [60, 70, 55]).all()
            and total.min() >= 210
            and mcp.max() < -8
            and pip.min() > 8
            and dip.min() > 8,
            "Open finger wrap on " + side + " " + digit,
        )
        wrap[digit] = {
            "min_flexion_deg": flex.min(1).tolist(),
            "min_total_deg": float(total.min()),
        }
    thumb = local(side + "_thumb_DIP_Link") - local(side + "_thumb_PIP_Link")
    alignment = (thumb * axis).sum(1) / np.linalg.norm(thumb, axis=1)
    require(alignment.min() > 0.55, "Thumb not alongside handle on " + side)
    return {
        "max_grip_drift_mm": float(drift.max()),
        "max_palm_axis_distance_mm": float(distance.max()),
        "max_palm_gap_mm": float(gap.max()),
        "median_palm_gap_mm": float(np.median(gap)),
        "thumb_min_axial_cos": float(alignment.min()),
        "wrap": wrap,
    }


def check(trace, physics):
    names = list(trace["names"])
    poses, links = trace["poses"], trace["links"]
    n = TICKS * SUBSTEPS
    require(
        len(set(names)) == 66
        and links.shape == (n, 66, 7)
        and poses.shape == (n, len(BODIES), 7)
        and tuple(trace["bodies"]) == BODIES
        and len(physics["reports"]) == n
        and trace["targets"].shape == (TICKS, 2, 28),
        "Incomplete performance",
    )
    expected = plan()
    feedback = np.zeros(2)
    palms = [names.index(s + "_hand_base_link") for s in SIDES]
    for tick in range(1, TICKS):
        step = tick * SUBSTEPS - 1
        expected[tick] = adjust(
            expected[tick], links[step, palms], poses[step, :2], feedback, tick
        )
    require(
        np.allclose(trace["targets"], expected, rtol=0, atol=1e-6),
        "Unexpected robot drive reference",
    )
    for a in (poses, links):
        require(
            np.isfinite(a).all()
            and np.allclose(np.linalg.norm(a[:, :, 3:], axis=2), 1, atol=1e-5),
            "Non-finite or unnormalised transform",
        )
    pairs, rows = physics["pairs"], physics["contacts"]
    require(
        rows.ndim == 2
        and rows.shape[1] == 10
        and np.isfinite(rows).all()
        and np.all(rows[:, 0:2] == np.floor(rows[:, 0:2]))
        and rows[:, 0:2].min() >= 0
        and np.all(np.diff(rows[:, 0]) >= 0)
        and rows[:, 1].max() < len(pairs)
        and (rows[:, 2] >= 0).all()
        and np.allclose(np.linalg.norm(rows[:, 7:], axis=1), 1, atol=1e-4)
        and np.array_equal(
            np.bincount(rows[:, 0].astype(int), minlength=n), physics["reports"]
        ),
        "Invalid PhysX report sequence",
    )
    require(physics["reports"][0] == 0, "Initial overlap or loaded contact at reset")
    depths = {}
    loads = np.zeros((n, 2, 5))
    pad_loads = np.zeros((n, 2))
    for key, (a, b, ca, cb, kind) in enumerate(pairs):
        co = rows[rows[:, 1] == key]
        require(len(co) > 0, "Empty contact pair")
        depths[a, b, kind] = max(depths.get((a, b, kind), 0.0), float(co[:, 3].max()))
        if b in STICKS:
            a, b, ca, cb = b, a, cb, ca
        require(a in STICKS and b in (*names, *PIECES), f"Unexpected contact {a}/{b}")
        if b in names:
            i = STICKS.index(a)
            side, digit, *_ = b.split("_")
            require(side == SIDES[i] and ca == "grip", "Grip outside shank")
            if digit == "hand":
                require(
                    b == side + "_hand_base_link"
                    and cb == side + "_palm_rubber_link"
                    and kind == "rigid",
                    "Unexpected palm or wrist contact",
                )
                force = pad_loads[:, i]
            else:
                require(digit in DIGITS, "Unexpected link on shank")
                force = loads[:, i, DIGITS.index(digit)]
            np.add.at(force, co[:, 0].astype(int), co[:, 2] * HZ)
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    result = {
        "safety": verify_motion(float(elbow), depths, set(names)),
        "substeps": n,
        "seconds": TICKS / RATE,
        "contact_points": len(rows),
        "first_loaded_step": int(rows[0, 0]),
        "hardware_or_floor_contacts": 0,
    }
    for i, side in enumerate(SIDES):
        hand = links[:, names.index(side + "_hand_base_link")]
        axes = Rotation.from_quat(poses[:, i, 3:]).as_matrix()[:, :, 2]
        posture = verify_hand_posture(
            hand[:, 3:], side, tool_axes=axes, min_down=0.65, min_web_cos=0.92
        )
        grasp = verify_grasp(links, names, poses[:, i], side)
        force = loads[:, i].reshape(TICKS, SUBSTEPS, 5).mean(axis=1)
        count = (force > 0.01).sum(1)
        # Allow the first control period for closure from the unloaded reset.
        sustained = loads[SUBSTEPS:, i] > 0.01
        require(
            count.min() >= 3 and sustained.sum(1).min() >= 3 and sustained[:, 0].all(),
            "Insufficient frictional support on " + side,
        )
        # The 71 native palm taxels sample a recessed surface. Require real
        # impulses on the pad collider independently of fingertip MT signals.
        pad = pad_loads[:, i]
        require(
            (pad > 0.01).mean() >= 0.8 and pad.mean() >= 1.0,
            "Weak palm support on " + side,
        )
        result[side] = dict(
            **posture,
            **grasp,
            palm_loaded_fraction=float((pad > 0.01).mean()),
            mean_palm_normal_n=float(pad.mean()),
            thumb_loaded_fraction=float(sustained[:, 0].mean()),
            min_loaded_digits=int(count.min()),
            min_loaded_digits_per_substep=int(sustained.sum(1).min()),
            mean_force_by_digit_n=force.mean(axis=0).tolist(),
        )
    axes = [Rotation.from_quat(poses[:, i, 3:]).as_matrix()[:, :, 2] for i in range(2)]
    opening = np.rad2deg(np.arccos(np.clip(np.sum(axes[0] * axes[1], axis=1), -1, 1)))
    require(opening.min() >= 60 and opening.max() <= 90, "Stick V outside matched grip")
    result["opening_deg"] = [float(opening.min()), float(opening.max())]
    impacts = detect(poses, pairs, rows)
    result["rhythm"] = timing(impacts)
    return result, impacts


def recheck(path):
    from pxr import Usd

    model = Path(__file__).resolve().parents[1] / "models/drumkit_physics.usdc"
    verify_rig(Usd.Stage.Open(str(model)))
    with (
        np.load(path / "trace.npz", allow_pickle=False) as trace,
        np.load(path / "physics.npz", allow_pickle=False) as physics,
    ):
        result, events = check(trace, physics)
        result["mt"] = verify_mt(physics)
    require(
        [hit.record() for hit in events]
        == json.loads((path / "impacts.json").read_text()),
        "Impact list differs from solver reports",
    )
    with wave.open(str(path / WAV), "rb") as stream:
        require(
            stream.getframerate() == SAMPLE_RATE
            and stream.getnchannels() == 2
            and stream.getsampwidth() == 2,
            "Expected 48 kHz stereo PCM",
        )
        frames = stream.getnframes()
        require(
            stream.readframes(frames) == synthesize(events).tobytes(),
            "WAV does not match measured excitations",
        )
    result["audio"] = {
        "events": len(events),
        "frames": frames,
        "rate": SAMPLE_RATE,
        "first_sample": events[0].sample,
    }
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    print(json.dumps(recheck(parser.parse_args().path), indent=2))
