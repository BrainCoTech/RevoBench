"""Three independent assembly skills sharing the viewer's private PhysX stage."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .assembly_motion import MAX_CHANGE, FingerRoll, Grasp, carry_residual, join, offset

PARAMETERS = Path(__file__).with_name("policies") / "assembly_bench" / "parameters_v2.json"
OBJECTS = ("nut", "gear60", "gear40", "gear20", "plug")
HANDS = ("left", "right")
PADS = ("thumb", "index", "middle")


def gear_release_offset(axis, frame):
    """Compensate the 40-tooth gear's slip in metres during descent."""
    # Resolve the measured bore tilt in world coordinates. For a lean toward
    # the hand the direction of slip changes as the shaft enters the bore.
    if axis[0] > 0.014:
        return (-0.00015, 0.0005)
    if axis[1] < -0.01:
        entry = np.clip((frame - 43) / 12, 0.0, 1.0)
        return (0.00035, 0.0001 - 0.00055 * entry)
    return (0.0, -0.0005)


class AssemblyBench:
    actions = ("Thread Nut", "Mesh Gear", "Insert Plug")
    targets = ("nut", "gear40", "plug")

    def __init__(self, sim):
        from .physics import BODY

        self.parameters = json.loads(PARAMETERS.read_text())
        self.weights = self.parameters["weights"]
        self.completed = set()
        self.released = {}
        self.results = {}
        self.sensor = None
        self.observe = None
        self.items = [sim.view.create_rigid_body_view("/" + name) for name in OBJECTS]
        self.parts = [sim.stage.GetPrimAtPath("/World/Objects/" + name) for name in OBJECTS]
        self.pads = [[f"{side}_{pad}_DIP_Link" for pad in PADS] for side in HANDS]
        self.wrists = [sim.meta.link_names.index("Link7_" + suffix) for suffix in ("L", "R")]
        self.contact = []
        for i, name in enumerate(self.targets):
            tips = [BODY + "/" + link for link in self.pads[int(i != 0)]]
            self.contact.append(
                sim.view.create_rigid_contact_view(["/" + name], [tips], max_contact_data_count=256)
            )

    def poses(self):
        return np.array([body.get_transforms()[0] for body in self.items], dtype=float)

    def show(self):
        from .physics import show_pose

        for prim, pose in zip(self.parts, self.poses(), strict=True):
            show_pose(prim, pose)

    def _calibration(self, sim):
        side = HANDS[self.side]
        if self.sensor is None or any(
            self.sensor.surfaces[hand].target != self.parts[2 * self.index] for hand in HANDS
        ):
            raise RuntimeError("Select the matching assembly workpiece for both MT hands")
        mt = self.sensor.hands[side].pressure
        self.pad_points = []
        for name in self.pads[self.side]:
            ids = [i for i, link in enumerate(mt.links) if link.GetName() == name]
            points = mt.points[np.isin(mt.link_ids, ids)]
            if not len(points):
                raise RuntimeError(f"No MT pad calibration for {name}")
            self.pad_points.append((sim.meta.link_names.index(name), points))

    def _forces(self, links):
        from .physics import STEP

        forces, points, _, _, counts, starts = self.contact[self.index].get_contact_data(STEP)
        normal = np.zeros(3)
        nearby = np.zeros(3)
        for j, (link, taxels) in enumerate(self.pad_points):
            count = int(counts[0, j])
            if not count:
                continue
            a = int(starts[0, j])
            contact = slice(a, a + count)
            force = np.abs(forces[contact].ravel())
            normal[j] = force.sum()
            xyz = links[link, :3]
            local = (points[contact] - xyz) @ Rotation.from_quat(links[link, 3:]).as_matrix()
            dist = np.linalg.norm(local[:, None, :] - taxels[None, :, :], axis=2)
            nearby[j] = force[dist.min(axis=1) < 0.006].sum()
        return normal, nearby

    def _check_previous(self, poses):
        for i in self.completed:
            key = self.targets[i]
            index = 2 * i
            report = self.results[key]
            distance = np.linalg.norm(poses[index, :3] - self.released[i]) * 1000
            report["subsequent_drift_mm"] = float(
                max(distance, report.get("subsequent_drift_mm", 0))
            )
            if i == 0:
                # Preserve the turn counts at release, but recheck advance at the new height.
                dz_mm = (self.released[i][2] - poses[index, 2]) * 1000
                errors = {
                    start: float(report[start]["lead_error_mm"] + dz_mm)
                    for start in ("from_roll_start", "from_frame_1278")
                }
                report["subsequent_lead_error_mm"] = errors
                if max(map(abs, errors.values())) >= 1:
                    report.update(passed=False, threading_passed=False)
                    raise RuntimeError("Previously threaded nut lost its lead alignment")
            if distance >= 1.0:
                report["passed"] = False
                raise RuntimeError(f"Previously placed {key} moved after release")

    def _step(self, sim, phase, label, controller):
        # Sample physics, tactile and articulation state before the corresponding
        # command. Only sim.step writes targets or advances the private stage.
        sim.show()
        objects = self.poses()
        self._check_previous(objects)
        links = sim.hand.get_link_transforms()[0]
        state = sim.hand.get_dof_positions()[0, sim.ids].copy()
        pressure = self.sensor.pressure()
        for side in HANDS:
            if np.shape(pressure.get(side)) != (451,) or not np.isfinite(pressure[side]).all():
                raise ValueError(f"Expected 451 finite MT channels for {side}")
        mt = pressure[HANDS[self.side]]
        normal, near = self._forces(links)
        target = controller(objects[2 * self.index], mt)
        if np.shape(target) != (28,) or not np.isfinite(target).all():
            raise RuntimeError("Expected 28 finite assembly targets")
        q = sim.target.copy()
        lo, hi = sim.bounds[self.side].T
        q[self.side] = np.clip(target, lo, hi)
        q = sim.target + np.clip(q - sim.target, -MAX_CHANGE, MAX_CHANGE)
        q = q.clip(*sim.bounds.transpose(2, 0, 1))
        self.trace.append(
            {
                "objects": objects,
                "wrist": links[self.wrists[self.side]].copy(),
                "phase": phase,
                "state": state[self.side],
                "command": q[self.side],
                "mt": mt.copy(),
                "normal": normal,
                "near": near,
            }
        )
        if self.observe:
            self.observe(
                62 + 2 * self.index,
                phase,
                state,
                q,
                pressure,
                objects,
                normal,
                near,
                self.trace[-1]["wrist"],
            )
        return sim.step(q, label)

    def _play(self, sim, path, phase, label, *, center=False, reference=None):
        for k, point in enumerate(path):

            def control(pose, mt, point=point, k=k):
                target = point.copy()
                thumb = mt[73:104].max()
                if center and thumb > 0.001:
                    goal = np.array([self.grasp.origin[0], 0.622])
                    if self.index == 1:
                        goal += gear_release_offset(self.gear_axis, k)
                    error = goal - pose[:2]
                    self.correction[:2] = np.clip(
                        self.correction[:2] + np.clip(0.083 * error, -0.00024, 0.00024),
                        -0.005,
                        0.005,
                    )
                elif not center:
                    self.correction *= 0.91
                if np.linalg.norm(self.correction) > 1e-6:
                    target = offset(
                        sim, self.side, target.clip(*sim.bounds[self.side].T), self.correction
                    )
                if self.side and reference is not None:
                    carry_residual(
                        target, self.weights[str(62 + 2 * self.index)], reference[k], thumb
                    )
                return target

            yield self._step(sim, phase, label, control)

    def _thread(self, sim):
        roll = FingerRoll(self.parameters["roll"], self.weights)
        elevated = offset(sim, 0, roll.rest, [0, 0, roll.cfg["rise_mm"] * 0.001])
        seated = self.poses()[0, 2]
        rest = offset(sim, 0, elevated, [0, 0, seated - 0.88052831])
        self.correction[:] = 0
        path = join(sim.target[0], rest, 76, open_thumb=True)
        yield from self._play(sim, [*path, *([rest] * 25)], 9, "Opening to roll")
        for i in range(32):
            if i == 15:
                dz = self.poses()[0, 2] - seated + 0.0004
                next_rest = offset(sim, 0, rest, [0, 0, dz])
                shift = join(rest, next_rest, 28, open_thumb=True)
                yield from self._play(
                    sim, [*([rest] * 5), *shift, *([next_rest] * 16)], 9, "Lowering open hand"
                )
                rest = next_rest
            pose = self.poses()[0]
            yaw = Rotation.from_quat(pose[3:]).as_euler("xyz")[2]
            roll.plan(rest, i, yaw)
            for t in range(45):
                yield self._step(
                    sim, 10 + i, f"Rolling {i + 1} / 32", lambda _, mt, t=t: roll.command(t, mt)
                )
            if np.linalg.norm(self.poses()[0, :2] - [-0.213, 0.622]) > 0.004:
                raise RuntimeError("Nut slipped off the stud")
        above = offset(sim, 0, rest, [0, 0, 0.063])
        path = [
            *([rest] * 6),
            *join(rest, above, 34, True),
            *join(above, sim.home[0], 65, True),
            *([sim.home[0]] * 15),
        ]
        yield from self._play(sim, path, 60, "Returning home")

    def run(self, sim, index):
        from .assembly_checks import evaluate, placement

        if index not in range(3) or index in self.completed:
            raise RuntimeError("Choose an unassembled workpiece or reset the scene")
        if self.weights["actor_condition"] != "G1V1T1":
            raise ValueError("Expected the G1V1T1 assembly policy")
        self.index = index
        self.side = int(index != 0)
        self._calibration(sim)
        self.trace = []
        self.correction = np.zeros(3)
        self.grasp = g = Grasp(sim, index, self.parameters[str(62 + index * 2)])
        home = sim.home[self.side]
        pick = g.pick(home)
        if index == 0:
            # Recenter on the measured nut when it has drifted during other skills.
            delta = self.poses()[0, :2] - [g.origin[0], 0.472]
            if np.linalg.norm(delta) > 0.0001:
                # Blend in during descent, hold through closure, fade out on lift.
                blend = np.interp(np.arange(len(pick)), [70, 105, 140, 177], [0, 1, 1, 0])
                for i, weight in enumerate(blend):
                    if weight:
                        pick[i] = offset(sim, self.side, pick[i], np.r_[weight * delta, 0])
        times = (
            np.interp(np.arange(1, len(pick) + 1), [0, 50, 78, 108, 142], [0, 70, 106, 138, 178])
            - 1
        )
        yield from self._play(sim, pick, 1, "Picking up", reference=times)
        yield from self._play(sim, g.carry(), 2, "Carrying", reference=178 + np.arange(82))
        if index == 1:
            self.gear_axis = Rotation.from_quat(self.poses()[2, 3:]).as_matrix()[:, 2]
        lower = g.lower()
        times = np.interp(np.arange(1, len(lower) + 1), [0, 64, 75], [0, 80, 104]) + 259
        yield from self._play(sim, lower, 3, "Seating", center=True, reference=times)
        release = g.release(self.poses()[2 * index, 1])
        yield from self._play(sim, release, 3, "Releasing", reference=364 + np.arange(len(release)))
        if index == 0:
            yield from self._thread(sim)
        else:
            yield from self._play(sim, g.withdraw(home), 30, "Returning home")
        rows = {key: np.array([row[key] for row in self.trace]) for key in self.trace[0]}
        final = self.poses()
        self._check_previous(final)
        for i in self.completed:
            check = placement(i, final)
            if not check["passed"]:
                self.results[self.targets[i]].update(check)
                raise RuntimeError(f"Previously placed {self.targets[i]} lost alignment")
        key = self.targets[index]
        self.results[key] = evaluate(index, rows, final)
        self.results[key]["end_poses_xyz_xyzw"] = final.tolist()
        if not self.results[key]["passed"]:
            raise RuntimeError(f"{key} did not pass physical verification")
        self.completed.add(index)
        self.released[index] = final[2 * index, :3].copy()
