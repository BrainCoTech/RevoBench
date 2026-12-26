"""Verify the two-handed stroke from measured PhysX data, in the moving handle frame."""

import numpy as np

from .safety import require

RATE = 60
MIN_LOAD_N = 0.005
# Prismatic joint frame0 on the original housing, scaled to scene millimetres.
CLOSED_MM = np.array([0.0057546, 0.0436443, 0.0051513]) * 1300


def check(rows, travel_mm=80.0):
    hold_ticks = int(0.5 * RATE)
    require(len(rows) >= hold_ticks + 2, "Missing release interval")
    require(np.isclose(travel_mm, 80.0), "Unexpected rail length")
    q = np.array([r.joints["travel"] for r in rows])
    require(
        np.isfinite(q).all() and q.min() >= -0.1 and q.max() <= travel_mm + 0.1, "Invalid travel"
    )
    shut = 0.1 * travel_mm
    require(q[0] <= shut, "Did not start closed")

    rel = np.array([r.r["knife"].T @ (r.p["slider"] - r.p["knife"]) for r in rows])
    residual = rel - CLOSED_MM - q[:, None] * [0.0, 1.0, 0.0]
    require(np.allclose(residual, 0, atol=0.01), "Joint reading differs from measured blade motion")

    def pad(name, part="housing"):
        return np.array([r.pads.get((name, part), 0.0) for r in rows])

    def force(a, b):
        return np.array([r.forces.get((a, b), 0.0) + r.forces.get((b, a), 0.0) for r in rows])

    # Check the actual collider as well as the aggregate link. Blade, spring
    # and button live on the same rigid body. Relying on the body alone would
    # count pushing the blade as a success.
    touching = np.zeros(len(rows), dtype=bool)
    on_case = np.zeros(len(rows), dtype=bool)
    measured = np.zeros((len(rows), 5))
    digits = ("right_thumb", "right_index", "right_middle", "left_thumb", "left_index")
    slots = {d + "_DIP_Link": i for i, d in enumerate(digits)}
    for i, r in enumerate(rows):
        for substep, a, b, kind, load, *_ in r.contacts:
            if b in ("blade", "spring") or a in ("blade", "spring"):
                raise RuntimeError("Robot contact with blade or spring")
            if b == "button" or a == "button":
                touching[i] = True
                require(
                    {a, b} == {"right_thumb_DIP_Link", "button"} and kind == "soft",
                    "Only the holding thumb pad may touch the button",
                )
                measured[i, 0] += load / 8
            if b == "housing" or a == "housing":
                on_case[i] = True
                body = a if b == "housing" else b
                require(
                    body.startswith(("right_", "left_")) and "_DIP_Link" in body,
                    "Only fingers may brace the housing",
                )
                if kind == "soft" and body in slots and slots[body] != 0:
                    measured[i, slots[body]] += load / 8
    for side in ("left", "right"):
        for part in ("blade", "spring"):
            require(not np.any(force(side, part)), f"Contact with {part}")

    require(
        not np.any(force("left", "slider") + force("left", "button")),
        "Support hand touched the slider",
    )
    button = pad("right_thumb", "button")
    hand = force("right", "slider")
    require(
        np.allclose(button, hand, atol=1e-7, rtol=0)
        and np.allclose(button, force("right", "button"), atol=1e-7, rtol=0),
        "Only the right thumb pad can drive the slider",
    )
    peak = int(q.argmax())
    require(q[peak] >= 0.8 * travel_mm, "Less than 80% extension")
    active = np.flatnonzero(q > shut)
    start, end = int(active[0]) - 1, int(active[-1]) + 1
    require(start >= 0 and end < len(rows), "Did not return to 10%")
    window = slice(start, end + 1)
    require(np.all(button[window] > MIN_LOAD_N), "Thumb pad lost the original slider")
    index, middle = pad("right_index"), pad("right_middle")
    support = (pad("left_thumb") > MIN_LOAD_N) & (pad("left_index") > MIN_LOAD_N)
    grip = (index > MIN_LOAD_N) & (middle > MIN_LOAD_N)
    require(np.all(grip[window]), "Driving hand lost the handle")
    require(np.all(support[window]), "Support hand lost the housing")
    # Grip through the complete pad contact, including the low-force seat
    # and the final substeps in which the rubber has yet to separate.
    require(np.all(grip[touching]), "Driving hand let go before the thumb")
    require(np.all(support[touching]), "Support hand left before the thumb")
    require(
        np.all(force("desk", "housing")[window] > 0)
        and np.all(force("desk", "housing")[touching] > 0),
        "Handle left the work surface",
    )
    grouped = np.column_stack([button, *(pad(d) for d in digits[1:])])
    require(
        np.allclose(grouped, measured, atol=1e-7, rtol=0),
        "Pad loads disagree with the substep contact records",
    )
    require(
        np.all(force("right", "housing")[touching] >= index[touching] + middle[touching] - 1e-7)
        and np.all(force("left", "housing")[touching] >= grouped[touching, 3:].sum(1) - 1e-7),
        "Handle load missing from a hand",
    )

    # Measure relative motion twice. A wrist sweep with a fixed thumb fails
    # even if the slider travels far enough. Recoil with no pad also fails.
    thumb = np.asarray([r.thumb_y for r in rows])
    in_palm = np.asarray([r.thumb_in_palm for r in rows])
    palm = np.asarray([r.palm_in_case for r in rows])
    require(
        np.isfinite(thumb).all() and np.isfinite(in_palm).all() and np.isfinite(palm).all(),
        "Invalid hand poses",
    )
    advance, reverse = thumb[peak] - thumb[start], thumb[peak] - thumb[end]
    excursion = np.linalg.norm(in_palm[[start, end]] - in_palm[peak], axis=1)
    require(
        min(advance, reverse) >= 0.5 * (q[peak] - shut),
        "Missing active thumb stroke in one direction",
    )
    require(
        excursion.min() >= 0.5 * (q[peak] - shut),
        "No independent thumb motion relative to the palm",
    )
    require(np.all(q[-hold_ticks:] <= shut), "Retraction did not hold")
    release = int(np.flatnonzero(touching | (hand > 0))[-1] + 1)
    require(len(rows) - release >= hold_ticks, "Thumb release shorter than 0.5 s")
    require(np.all(q[release - 1 :] <= shut), "Slide moved after release")
    handle = force("left", "housing") + force("right", "housing")
    clear = int(np.flatnonzero(touching | on_case | (hand + handle > 0))[-1] + 1)
    require(len(rows) - clear >= hold_ticks, "Hands not clear of handle")
    case = np.array([r.p["knife"][:2] for r in rows])
    held = (button > MIN_LOAD_N) & grip & support
    return {
        "travel_limit_mm": travel_mm,
        "extended_mm": float(q[peak]),
        "extended_pct": float(q[peak] * 100 / travel_mm),
        "retracted_mm": float(q[-1]),
        "retracted_pct": float(q[-1] * 100 / travel_mm),
        "at_release_mm": float(q[release - 1]),
        "max_after_release_mm": float(q[release:].max()),
        "released_seconds": (len(rows) - release) / RATE,
        "both_clear_seconds": (len(rows) - clear) / RATE,
        "stroke_start_tick": start + 1,
        "peak_tick": peak + 1,
        "stroke_end_tick": end + 1,
        "last_slider_contact_tick": release,
        "last_slider_force_tick": int(np.flatnonzero(hand > 0)[-1] + 1),
        "last_handle_contact_tick": clear,
        "button_contact_ticks": int(touching.sum()),
        "held_button_ticks": int(np.sum(touching & grip & support)),
        "max_after_both_clear_mm": float(q[clear:].max()),
        "held_ticks": int(held.sum()),
        "stroke_ticks": end - start + 1,
        "held_stroke_ticks": int(held[window].sum()),
        "right_middle_grip_ticks": int((middle[window] > MIN_LOAD_N).sum()),
        "travel_consistency_mm": float(np.abs(residual).max()),
        "thumb_forward_mm": float(advance),
        "thumb_return_mm": float(reverse),
        "thumb_relative_to_palm_mm": excursion.tolist(),
        "palm_travel_mm": float(np.linalg.norm(palm[window] - palm[start], axis=1).max()),
        "housing_drift_xy_mm": float(np.linalg.norm(case - case[0], axis=1).max()),
        "housing_drift_stroke_mm": float(np.linalg.norm(case[window] - case[start], axis=1).max()),
        "blade_contacts": 0,
        "spring_contacts": 0,
        "support_hand_slider_contacts": 0,
    }
