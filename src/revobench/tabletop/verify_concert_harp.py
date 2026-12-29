"""Reconstruct releases, the two parts, posture and MT from native telemetry."""

import json
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .concert_harp_audio import RATE, PhysicalDampEvent, PhysicalPluckEvent
from .concert_harp_model import (
    BOTTOM,
    CENTRES,
    COUNT,
    FINGERS,
    HZ,
    LENGTHS,
    SIDES,
    STRINGS,
    SUBSTEPS,
    TOP,
    Y,
)
from .safety import require, verify_hand_posture, verify_motion


def load_trace(path):
    with np.load(path, allow_pickle=False) as d:
        return dict(
            links=d["links"],
            names=d["names"].tolist(),
            poses=d["poses"],
            velocities=d["velocities"],
            contacts=json.loads(str(d["contacts"])),
        )


def events(contacts, poses, velocities):
    """Detect a loaded pad, separation and an unforced reverse excursion.

    The centre of a span is halfway from its fixed pivot to the seam.
    Twice its horizontal displacement/velocity measures the seam mode.
    The input clock is 1-based, just like Manipulation.clock.
    """
    hits = defaultdict(list)
    for step, a, b, kind, force, _depth, _x, _y, z in contacts:
        if a in STRINGS:
            a, b = b, a
        if b in STRINGS and kind == "soft" and force > 1e-6:
            hits[STRINGS.index(b) // 2, a].append((step, force, z))

    plucks, damps = [], []
    for (k, link), rows in hits.items():
        side, finger, *_ = link.split("_")
        require(
            side in SIDES and finger in FINGERS and link == f"{side}_{finger}_DIP_Link",
            "Release must come from a playing fingertip",
        )
        sign = 1 if side == "left" else -1
        offsets = poses[:, 2 * k, 0].astype(float) * (sign * 2000)
        speed = velocities[:, 2 * k, 0].astype(float) * (-2 * sign)
        measures = np.asarray(rows)
        # A compliant pad can lose its normal impulse for up to two substeps
        # immediately after impact. Keep that transient in the same attack.
        for group in np.split(measures, np.flatnonzero(np.diff(measures[:, 0]) > 3) + 1):
            first, last = int(group[0, 0]), int(group[-1, 0])
            if np.max(group[:, 1]) < 0.025:
                continue
            damps.append(PhysicalDampEvent(first, k))
            # The first unloaded step is the onset. Wait to confirm the
            # rebound, without dating the onset at the later turning point.
            if last - first < 3 or last + 18 > len(offsets):
                continue
            peak = first - 1 + int(np.argmax(offsets[first - 1 : last]))
            reverse = -offsets[last : last + 18].min()
            rebound = speed[last : last + 8].max()
            if offsets[peak] < 1 or reverse < 0.2 or rebound < 0.05:
                continue
            z = np.average(group[:, 2], weights=group[:, 1])
            beta = (z - BOTTOM[k]) / (TOP[k] - BOTTOM[k])
            require(0 < beta < 1, "Contact outside the speaking length")
            plucks.append(
                PhysicalPluckEvent(
                    last + 1,
                    k,
                    side,
                    finger,
                    first,
                    peak + 1,
                    float(group[:, 1].max()),
                    float(offsets[peak]),
                    float(rebound),
                    float(beta),
                    float(reverse),
                )
            )
    return sorted(plucks, key=lambda e: e.step), sorted(damps, key=lambda e: e.step)


def verify_flexion(links, names, side, plucks):
    """Recover MCP/PIP/DIP angles from the articulated links, not drive targets."""
    from scipy.spatial.transform import Rotation

    from ..motion import FLEX
    from .concert_harp_motion import FIRST

    def link(finger, joint):
        return links[:, names.index(f"{side}_{finger}_{joint}_Link")]

    thumb_height = 1000 * (link("thumb", "DIP")[:, 2] - link("index", "DIP")[:, 2])
    require(thumb_height.min() > 0, f"Thumb below index on {side}")
    palm = links[:, names.index(f"{side}_hand_base_link"), :3]
    sign = 1 if side == "left" else -1
    ready = slice((FIRST - 31) * SUBSTEPS, (FIRST - 27) * SUBSTEPS)
    idle = {"ready": ready, "final": slice(-4 * SUBSTEPS, None)}
    postures = {key: {} for key in idle}
    gains, travel, delays = [], [], []
    for finger in (*FINGERS[1:], "little"):
        axis = np.asarray(FLEX[finger.title()]) * [sign, 1, sign]
        parent = Rotation.from_quat(link(finger, "MPR")[:, 3:])
        angles = []
        for joint in ("MCP", "PIP", "DIP"):
            child = Rotation.from_quat(link(finger, joint)[:, 3:])
            angles.append((parent.inv() * child).as_rotvec() @ axis)
            parent = child
        flex = np.stack(angles, axis=1)
        for key, window in idle.items():
            measured = flex[window]
            require(
                np.all(measured >= [0.35, 0.45, 0.25]) and np.all(measured <= [0.55, 0.75, 0.45]),
                f"Unarched {side} {finger} at {key}",
            )
            postures[key][finger] = np.median(measured, axis=0).tolist()

        distance = 1000 * np.linalg.norm(link(finger, "DIP")[:, :3] - palm, axis=1)
        for event in plucks:
            if event.hand != side or event.finger != finger:
                continue
            # The fastest bass notes are 25 ticks apart. Allow time for the
            # current digit to close and open again before the next attack.
            start = event.step - 1
            curve = flex[start : start + 22 * SUBSTEPS].sum(axis=1)
            peak = int(np.argmax(curve))
            gain = float(curve[peak] - curve[0])
            inward = float(distance[start] - distance[start + peak])
            require(
                gain > 1.0 and inward > 20 and curve[peak] - curve[-1] > 0.6,
                f"Missing follow-through on {side} {finger}, step {event.step}",
            )
            gains.append(gain)
            travel.append(inward)
            delays.append(1000 * peak / HZ)

    require(bool(gains), f"No finger closures on {side}")
    return dict(
        rest_rad=postures,
        thumb_above_index_min_mm=float(thumb_height.min()),
        closures=len(gains),
        peak_delay_ms=[min(delays), max(delays)],
        flexion_gain_rad=[min(gains), max(gains)],
        dip_towards_palm_mm=[min(travel), max(travel)],
    )


def verify(*, links, names, poses, velocities, contacts):
    from .concert_harp_motion import TICKS, part

    n = TICKS * SUBSTEPS
    require(
        len(set(names)) == 66
        and links.shape == (n, 66, 7)
        and poses.shape == (n, 2 * COUNT, 7)
        and velocities.shape == (n, 2 * COUNT, 6),
        "Incomplete 480 Hz trace",
    )
    require(all(np.isfinite(x).all() for x in (links, poses, velocities)), "Nonfinite telemetry")
    require(
        np.allclose(np.linalg.norm(poses[:, :, 3:], axis=-1), 1, atol=1e-5),
        "Invalid span orientation",
    )
    require(
        np.max(abs(poses[:, :, 1] - np.repeat(Y, 2))) < 0.0001
        and np.max(abs(poses[:, :, 2] - CENTRES.ravel())) < 0.0003,
        "Anchor drift",
    )
    seam = 2000 * np.abs(poses[:, ::2, 0] - poses[:, 1::2, 0])
    require(seam.max() < 0.10 and np.max(abs(poses[:, :, 0])) < 0.006, "Broken or overdrawn string")
    require(np.max(abs(poses[-HZ // 4 :, :, 0])) < 0.00005, "Strings did not settle")
    pairs = defaultdict(float)
    for step, a, b, kind, force, depth, x, y, z in contacts:
        require(
            1 <= step <= n and np.isfinite([force, depth, x, y, z]).all() and force >= 0,
            "Malformed contact",
        )
        if a in STRINGS:
            a, b = b, a
        pairs[a, b, kind] = max(pairs[a, b, kind], depth)
        require(
            a in names
            and b in STRINGS
            and kind == "soft"
            and a in {f"{s}_{f}_DIP_Link" for s in SIDES for f in FINGERS},
            f"Non-pad or unintended contact {a} / {b}",
        )
        i = STRINGS.index(b)
        require(
            abs(y - Y[i // 2]) < 0.002
            and abs(x - 2 * poses[step - 1, i, 0]) < 0.004
            and abs(z - CENTRES.ravel()[i]) < LENGTHS.ravel()[i] * 0.5 + 0.002
            and np.linalg.norm(links[step - 1, names.index(a), :3] - [x, y, z]) < 0.04,
            "Contact inconsistent with measured fingertip or string",
        )
    elbow = links[:, [names.index("Link4_L"), names.index("Link4_R")], 2].max()
    safety = verify_motion(
        elbow, pairs, set(names), worktops=("Floor", "Walnut", "Maple", "Brass", "Gold", "Ebony")
    )
    require(safety["soft_max_mm"] <= 4, "Pad compressed beyond depth scale")
    posture = {}
    for side in SIDES:
        palm, index, little = (
            links[:, names.index(side + "_" + key)]
            for key in ("hand_base_link", "index_MCP_Link", "little_MCP_Link")
        )
        posture[side] = verify_hand_posture(
            palm[:, 3:],
            side,
            tool_axes=np.tile([0.0, 0.0, 1.0], (n, 1)),
            min_web_cos=0.80,
            min_inward=0.80,
            min_overhand=None,
        )
        height = 1000 * (index[:, 2] - little[:, 2])
        require(height.min() > 50, "Inverted hand")
        posture[side]["min_index_above_little_mm"] = float(height.min())

    plucks, damps = events(contacts, poses, velocities)
    errors = []
    played = {}
    for s, side in enumerate(SIDES):
        expected = part(s)
        actual = [e for e in plucks if e.hand == side]
        require(len(expected) == len(actual), f"Missing or extra release on {side}")
        for (tick, k, f), e in zip(expected, actual, strict=True):
            require(e.string == k and e.finger == FINGERS[f - 1], "Incorrect string or fingering")
            errors.append(abs(e.step - tick * SUBSTEPS))
        played[side] = len(actual)
    require(max(errors) <= int(0.06 * HZ), "Release outside musical pulse")
    require(all(3.5 <= e.deflection_mm <= 8 for e in plucks), "String draw outside 3.5–8 mm")
    require(
        len(damps) == len(plucks)
        and {(d.step, d.string) for d in damps} == {(e.contact_step, e.string) for e in plucks},
        "Unintended string contact",
    )
    return dict(
        passed=True,
        physics_hz=HZ,
        control_hz=HZ // SUBSTEPS,
        steps=n,
        duration_s=n / HZ,
        plucks=len(plucks),
        expected=sum(len(part(i)) for i in range(2)),
        hands=played,
        hit_rate=len(plucks) / sum(len(part(i)) for i in range(2)),
        contacts=len(contacts),
        max_timing_error_ms=1000 * max(errors) / HZ,
        seam_error_mm=float(seam.max()),
        safety=safety,
        posture=posture,
        flexion={side: verify_flexion(links, names, side, plucks) for side in SIDES},
        **{
            key: [min(getattr(p, key) for p in plucks), max(getattr(p, key) for p in plucks)]
            for key in ("deflection_mm", "rebound_m_s", "reverse_mm", "beta", "peak_force_n")
        },
    )


def verify_mt(plucks, steps, mt_steps, mt):
    """Validate the very same 60 Hz snapshots consumed by the Viewer."""
    require(
        np.array_equal(mt_steps, np.arange(SUBSTEPS, steps + 1, SUBSTEPS))
        and mt.shape == (len(mt_steps), 2, 5, 3)
        and np.isfinite(mt).all()
        and np.all(mt >= 0),
        "Missing or delayed MT frames",
    )
    per_hand = {}
    for i, side in enumerate(SIDES):
        observed = []
        digits = set()
        for e in plucks:
            if e.hand != side:
                continue
            active = (mt_steps >= e.contact_step) & (mt_steps < e.step)
            values = mt[active, i, FINGERS.index(e.finger)]
            simultaneous = np.all(values > [0.005, 1.0e-6, 1.0e-7], axis=1)
            require(
                simultaneous.any(), f"Missing synchronous MT at {side} {e.finger}, step {e.step}"
            )
            digits.add(e.finger)
            observed.append(values[simultaneous].max(axis=0))
        require(set(FINGERS) == digits, "Incomplete concert fingering")
        depth, marker, pressure = np.max(observed, axis=0)
        require(0 < depth <= 4, "MT depth exceeds native display range")
        per_hand[side] = dict(
            plucks=len(observed),
            fingers=sorted(digits),
            peak_depth_mm=float(depth),
            peak_marker_mm=float(marker),
            peak_pressure=float(pressure),
        )
    return dict(frame_lag=0, frames=len(mt_steps), hands=per_hand)


def recheck(directory, soundbank=None):
    from scipy.io import wavfile

    from .concert_harp_audio import render

    folder = Path(directory)
    trace = load_trace(folder / "trace.npz")
    result = verify(**trace)
    plucks, damps = events(trace["contacts"], trace["poses"], trace["velocities"])
    steps = result["steps"]
    with np.load(folder / "physics.npz", allow_pickle=False) as raw:
        require(
            np.array_equal(raw["clock"], np.arange(1, steps + 1))
            and raw["targets"].shape == (steps // SUBSTEPS, 2, 28),
            "Invalid control clock",
        )
        for key in ("links", "names", "poses", "velocities"):
            require(np.array_equal(raw[key], trace[key]), f"Inconsistent {key} evidence")
        require(json.loads(str(raw["contacts"])) == trace["contacts"], "Contact records differ")
        ticks = steps // SUBSTEPS
        require(
            np.array_equal(
                raw["mt_counters"], np.repeat(np.arange(1, ticks + 1)[:, None], 2, axis=1)
            )
            and raw["matrix_errors"].shape == (ticks,)
            and np.all((raw["matrix_errors"] >= 0) & (raw["matrix_errors"] < 2e-6)),
            "MT link transforms out of sync",
        )
        expected_targets = ["/World/Objects/" + n for n in STRINGS]
        require(raw["targets_mt"].tolist() == [expected_targets] * 2, "Incorrect MT target set")
        pressure = raw["pressure"]
        regions = raw["regions"]
        mt = raw["mt"]
        require(
            pressure.shape == (ticks, 2, 451)
            and np.isfinite(pressure).all()
            and pressure.min() >= 0
            and regions.shape == (2, 451),
            "Invalid pressure channels",
        )
        for i, labels in enumerate(regions):
            for j, finger in enumerate((*FINGERS, "little")):
                values = pressure[:, i, labels == finger + "_tip"]
                require(
                    values.size and np.array_equal(values.max(axis=1), mt[:, i, j, 2]),
                    "Pressure disagrees with measured MT channels",
                )
        result["mt"] = verify_mt(plucks, steps, raw["mt_steps"], mt)
        result["mt"]["max_matrix_error"] = float(raw["matrix_errors"].max())

    log = json.loads((folder / "plucks.json").read_text(encoding="utf8"))
    require(
        log["plucks"] == [asdict(p) for p in plucks] and log["damps"] == [asdict(d) for d in damps],
        "Audio events do not match PhysX",
    )
    audio = log["audio"]
    starts = [round(e.step * RATE / HZ) for e in plucks]
    require(starts == audio["onsets"], "Incorrect sample positions")
    sr, pcm = wavfile.read(folder / "concert_harp_canon_in_d.wav")
    require(
        sr == audio["sample_rate"] == RATE
        and pcm.shape == (round(steps * RATE / HZ), 2)
        and pcm.dtype == np.int16
        and not pcm[: min(starts)].any()
        and np.max(abs(pcm.astype(float))) < 32767
        and np.any(pcm[:, 0] != pcm[:, 1]),
        "Invalid stereo waveform or audio before the first release",
    )
    reproduced = soundbank is not None or audio["source"] == "modal"
    if reproduced:
        expected, meta = render(plucks, damps, steps, soundbank)
        require(
            meta == audio and np.max(abs(expected.astype(float) - pcm)) <= 1,
            "Waveform differs from physical event mix",
        )
    result["audio"] = dict(
        source=audio["source"],
        hall_ir=audio["hall_ir"],
        releases=len(starts),
        sample_rate=sr,
        frames=len(pcm),
        max_sync_error_ms=max(
            abs(i / RATE - e.step / HZ) for i, e in zip(starts, plucks, strict=True)
        )
        * 1000,
        waveform_rechecked=reproduced,
    )
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--soundbank", type=Path)
    args = parser.parse_args()
    print(json.dumps(recheck(args.directory, args.soundbank), indent=2))
