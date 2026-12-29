"""Check every PhysX substep of the built-in cube solves in Kit.

Run with Isaac Sim Python and the project on PYTHONPATH. Pass seed numbers to
check a subset. Each JSON line reports the solve and contact verdict separately.
Peak tuples give the value, physics step and two actors. Forces are per point.
"""

import argparse
import json
import math
import traceback
from pathlib import Path

import revobench


class Contacts:
    """Keep force and separation maxima independently, including zero-impulse overlaps."""

    def __init__(self, robot, rigid_mm):
        self.robot = robot
        self.rigid_mm = rigid_mm
        self.depths = {}
        self.peaks = {}
        self.over_steps = {}
        self.self_steps = set()
        self.table_steps = set()

    def record(self, step, pair, depth, force):
        a, b, kind = pair
        if not math.isfinite(depth) or not math.isfinite(force):
            raise ValueError("Invalid contact sample")
        if force <= 0 and depth <= 0:
            return
        self.depths[pair] = max(self.depths.get(pair, 0), depth)
        first, second = a in self.robot, b in self.robot
        if first and second:
            self.self_steps.add(step)
        if (first or second) and "Table" in (a, b):
            self.table_steps.add(step)
        # Compliant pad compression is distinct from shell penetration. Keep
        # both kinds in the self-contact count and in verify_motion's input.
        if kind == "soft":
            group = "pad"
        elif first and second:
            group = "self"
        elif "Table" in (a, b):
            group = "table"
        elif first or second:
            group = "hand"
        else:
            group = "cube"
        if kind == "rigid" and depth > self.rigid_mm:
            self.over_steps.setdefault(group, set()).add(step)
        for name, value in (("mm", max(0, depth)), ("N", force)):
            key = f"{group}_{name}"
            if key not in self.peaks or value > self.peaks[key][0]:
                self.peaks[key] = (value, step, a, b)


def check(sim, example):
    import numpy as np
    from pxr import PhysicsSchemaTools, UsdShade, UsdUtils

    from revobench.physics import STEP
    from revobench.tabletop.safety import RIGID_MM, reporting_links, verify_motion

    stage = UsdUtils.StageCache.Get().Find(sim.sid)
    links = reporting_links(sim)
    contacts = Contacts(links, RIGID_MM)
    pairs = {}
    elbows = [sim.meta.link_names.index("Link4_" + side) for side in "LR"]
    fingers = sim.ids[1, 7:]
    bounds = sim.hand.get_dof_limits()[0].copy()
    last = 0
    previous = target = None
    height = speed = difference = 0.0
    slew = lead = excess = 0.0

    def soft(collider):
        prim = stage.GetPrimAtPath(PhysicsSchemaTools.intToSdfPath(collider))
        if not prim:
            raise RuntimeError("Missing collision shape")
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")[0]
        if not material:
            return False
        attr = material.GetPrim().GetAttribute("physxMaterial:compliantContactStiffness")
        return (attr.Get() or 0) > 0

    def sample():
        nonlocal last, previous, height, speed, difference
        nonlocal target, slew, lead, excess
        if sim.clock == last:
            return
        if sim.clock != last + 1:
            raise RuntimeError("Missed a physics substep")
        last = sim.clock
        q = sim.hand.get_dof_positions()[0].copy()
        v = sim.hand.get_dof_velocities()[0]
        z = sim.hand.get_link_transforms()[0, elbows, 2]
        if not (np.isfinite(q).all() and np.isfinite(v).all() and np.isfinite(z).all()):
            raise RuntimeError("Invalid robot state")
        height = max(height, float(z.max()))
        speed = max(speed, float(np.abs(v).max()))
        excess = max(excess, float((bounds[:, 0] - q).max()), float((q - bounds[:, 1]).max()))
        if previous is not None:
            difference = max(difference, float(np.abs(q - previous).max()) / STEP)
        if last % 8 == 1:
            current = sim.hand.get_dof_position_targets()[0, fingers].copy()
            if not np.isfinite(current).all():
                raise RuntimeError("Invalid finger targets")
            if target is not None:
                slew = max(slew, float(np.abs(current - target).max()))
                lead = max(lead, float(np.abs(current - previous[fingers]).max()))
            target = current
        previous = q
        headers, points = sim.sim.get_contact_report()
        for h in headers:
            if not h.num_contact_data:
                continue
            key = h.collider0, h.collider1
            if key not in pairs:
                a, b = (PhysicsSchemaTools.intToSdfPath(x).name for x in (h.actor0, h.actor1))
                pairs[key] = a, b, "soft" if any(map(soft, key)) else "rigid"
            pair = pairs[key]
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                point = points[i]
                depth = -1000 * point.separation
                force = abs(sum(x * y for x, y in zip(point.impulse, point.normal))) / STEP
                contacts.record(last, pair, depth, force)

    before = sim.before_step

    def observe():
        sample()
        before()

    sim.before_step = observe
    result = {"example": example, "solved": False, "passed": False}
    try:
        for _ in sim.task.reset(*example):
            pass
        for _ in sim.task.run(sim, 1):
            pass
        sample()  # There is no following before_step for the last substep.
        result["solved"] = True
        if "hand_mm" not in contacts.peaks or "cube_mm" not in contacts.peaks:
            raise RuntimeError("Missing hand or cubelet contact evidence")
        verify_motion(height, contacts.depths, links, worktops=("Table",))
        result["passed"] = True
    except RuntimeError as error:
        result["error"] = str(error)
    finally:
        sim.before_step = before
    result.update(
        steps=last, elbow_m=height, velocity_rad_s=speed, position_delta_rad_s=difference,
        max_lead_rad=lead, max_slew_rad=slew, angle_max_excess_deg=math.degrees(excess),
        peaks=contacts.peaks, rigid_over_steps=len(set().union(*contacts.over_steps.values())),
        rigid_over_by_group={k: sorted(v) for k, v in contacts.over_steps.items()},
        self_steps=len(contacts.self_steps), table_steps=len(contacts.table_steps),
    )
    return result


def run(seeds):
    import torch
    from pxr import Usd

    from revobench.cube_reorient import SingleCube
    from revobench.physics import Manipulation

    torch.set_num_threads(1)
    if set(seeds) - {seed for seed, _ in SingleCube.examples}:
        raise ValueError("Select a built-in cube example")
    failed = []
    for example in SingleCube.examples:
        if seeds and example[0] not in seeds:
            continue
        scene = "cube_reorient"
        stage = Usd.Stage.Open(str(Path(revobench.__file__).parent / "scenes" / f"{scene}.usda"))
        sim = Manipulation(stage, stage.GetSessionLayer(), scene, SingleCube)
        try:
            result = check(sim, example)
            print(json.dumps(result, allow_nan=False), flush=True)
            if not result["passed"]:
                failed.append(example)
        finally:
            sim.close()
    if failed:
        raise RuntimeError(f"Cube contact checks failed for {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("seeds", type=int, nargs="*")
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {"headless": True, "multi_gpu": False, "active_gpu": args.gpu, "limit_cpu_threads": 4}
    )
    try:
        run(args.seeds)
    except Exception:
        traceback.print_exc()
        app.app.post_quit(1)
        app.update()
        raise
    finally:
        app.close()
