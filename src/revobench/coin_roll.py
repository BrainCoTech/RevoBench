"""Finger rolls and hand-to-hand tosses in a private Isaac Sim PhysX scene."""

from pathlib import Path

import numpy as np

from .physics import BODY, STEP, Physics, joint_names, show_pose
from .tabletop.safety import RIGID_MM

PLANS = Path(__file__).with_name("policies") / "coin_physx"
SIDES = ("left", "right")
FINGERS = ("index", "middle", "ring", "little")
INDEX = np.array([0], np.int32)
PAD_MM = 2.0
ROLL_STEP_M = 0.007
END_NORMAL_Z = 0.98


def check_depth(separation, compliant):
    """The silicone indentation budget applies only to the compliant collider."""
    depth = -1000.0 * separation
    if not np.isfinite(depth) or (depth >= PAD_MM if compliant else depth > RIGID_MM):
        surface = "pad" if compliant else "shell"
        raise RuntimeError(f"Excessive coin penetration on {surface}: {depth:.4f} mm")


def pad_shapes(sid):
    # A DIP link also carries the hard nail. A link or finger name alone
    # cannot distinguish those contacts in the force matrix.
    from pxr import PhysicsSchemaTools, UsdPhysics, UsdShade, UsdUtils

    stage = UsdUtils.StageCache.Get().Find(sid)
    shapes = set()
    for p in stage.Traverse():
        if not p.HasAPI(UsdPhysics.CollisionAPI):
            continue
        material = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial("physics")[0]
        if material:
            stiffness = material.GetPrim().GetAttribute(
                "physxMaterial:compliantContactStiffness"
            )
            if stiffness and (stiffness.Get() or 0) > 0:
                shapes.add(PhysicsSchemaTools.sdfPathToInt(p.GetPath()))
    return shapes


class CoinRoll(Physics):
    """Keep one PhysX stage alive from the initial roll through the catch."""

    def __init__(self, stage, edits, hand, direction):
        if hand not in SIDES or direction not in SIDES:
            raise ValueError("Invalid coin skill")
        self.source = SIDES.index(hand)
        self.direction = direction
        self.route = (0, 1, 2, 3) if hand != direction else (3, 2, 1, 0)
        self.clock = self.tick = self.hold = 0
        self.reached = self.gap = self.flips = 0
        self.returning = self.toss = self.complete = self.edge = False
        self.key = f"{hand}_{direction}"
        with np.load(PLANS / f"roll_{self.key}.npz") as plan:
            self.start = plan["start"]
            self.initial = plan["coin"]
            self.commands = plan["commands"]
            self.actor_condition = str(plan["actor_condition"])
        super().__init__(stage, edits, "coin_roll")

    def _continuation(self, prefix):
        # Only switch joint targets. Keep the solver, clock, contacts and
        # measured state of the coin and both hands across the boundary.
        path = PLANS.parent / "coin_chain" / f"{prefix}_{self.key}.npz"
        with np.load(path) as plan:
            self.commands = plan["commands"]
            self.actor_condition = str(plan["actor_condition"])

    @property
    def can_return(self):
        # Only index launches have a verified catch on the next index finger.
        return (
            self.toss and self.complete and not self.returning and self.route[-1] == 0
        )

    def start_return(self):
        if not self.can_return:
            raise RuntimeError("No return roll for this catch")
        self._continuation("return_roll")
        self.returning = True
        self.toss = self.complete = self.edge = False
        self.source = 1 - self.source
        self.route = (0, 1, 2, 3)
        self.initial = self.pose.copy()
        self.previous_nz = self._normal_z()
        self.tick = self.hold = self.reached = self.gap = self.flips = 0

    def start_toss(self):
        if self.toss or not self.complete:
            raise RuntimeError("Finish the roll before tossing")
        self._continuation("return_toss" if self.returning else "toss_after")
        self.toss = True
        self.complete = self.launched = self.caught = False
        self.tick = self.flight = self.gap = self.hold = 0

    def bind(self):
        self.pads = pad_shapes(self.sid)
        self.ids = np.array(
            [
                [self.meta.dof_names.index(n) for n in joint_names(side)]
                for side in SIDES
            ]
        )
        self.coin = self.view.create_rigid_body_view("/coin")
        self.display_coin = self.stage.GetPrimAtPath("/World/Objects/coin")
        names = [n for n in self.meta.link_names if n.startswith(("left_", "right_"))]
        self.touch = self.view.create_rigid_contact_view(
            "/coin", [f"{BODY}/{n}" for n in names], max_contact_data_count=128
        )
        self.fingers = np.array(
            [
                [
                    [
                        names.index(f"{side}_{finger}_{joint}_Link")
                        for joint in ("MPR", "MCP", "PIP", "DIP")
                    ]
                    for finger in FINGERS
                ]
                for side in SIDES
            ]
        )
        self.non_fingers = np.ones(len(names), dtype=bool)
        self.non_fingers[self.fingers] = False
        self.command = np.empty((1, 56), np.float32)
        self.command[0, self.ids] = self.start
        self.hand.set_dof_positions(self.command, INDEX)
        self.hand.set_dof_velocities(np.zeros_like(self.command), INDEX)
        self.hand.set_dof_position_targets(self.command, INDEX)
        self.coin.set_transforms(self.initial[None].copy(), INDEX)
        self.coin.set_velocities(np.zeros((1, 6), np.float32), INDEX)
        self.pose = self.initial
        self.previous_nz = self._normal_z()
        self.show()

    def show_objects(self):
        show_pose(self.display_coin, self.pose)

    def _normal_z(self):
        x, y = self.pose[3:5]
        return 1 - 2 * (x * x + y * y)

    def _check_contacts(self, count):
        # PhysX reports collider IDs before reduction to per-link tensors.
        # Unknown or unbound surfaces always receive the hard limit.
        headers, points = self.sim.get_contact_report()
        reported = 0
        for h in headers:
            compliant = h.collider0 in self.pads or h.collider1 in self.pads
            start = h.contact_data_offset
            reported += h.num_contact_data
            for i in range(start, start + h.num_contact_data):
                check_depth(points[i].separation, compliant)
        if reported < count:
            raise RuntimeError("Missing coin collider contact report")

    def _roll(self, forces):
        loads = forces[self.fingers[self.source]].sum(axis=1)
        total = forces.sum()
        self.gap = self.gap + 1 if loads.sum() < 1e-5 else 0
        if self.gap >= 24 or self.pose[2] <= 1.065:
            raise RuntimeError("Coin lost")
        if loads.max() >= 10:
            raise RuntimeError("Excessive coin contact force")
        nz = self._normal_z()
        if nz * self.previous_nz < 0:
            self.flips += 1
        if nz:
            self.previous_nz = nz
        self.edge |= abs(nz) < 0.15
        if self.reached < 4 and (self.reached == 0 or self.edge):
            i = self.route[self.reached]
            if loads[i] > 0.015 and loads.argmax() == i and (-1) ** i * nz > 0.88:
                self.reached += 1
                self.edge = False
        end = self.route[-1]
        supported = loads[end] > 0.01 and total - loads[end] < 1e-5
        self.hold = self.hold + 1 if supported and (-1) ** end * nz > 0.88 else 0

    def _toss(self, forces, count):
        if self.pose[2] < 0.92:
            raise RuntimeError("Coin lost")
        if forces[self.non_fingers].sum() > 1e-5:
            raise RuntimeError("Coin touched the palm or thumb")
        loads = forces[self.fingers].sum(axis=2)
        source = loads[self.source].sum()
        target = loads[1 - self.source].sum()
        if source > 1e-5:
            if self.caught or source - loads[self.source, self.route[-1]] > 1e-5:
                raise RuntimeError("Coin left its launch finger")
            self.launched = True
            self.flight = 0
        if not self.caught:
            # Proximity contacts can precede the first nonzero catch impulse.
            self.gap = self.gap + 1 if self.launched and not count else 0
            self.flight = max(self.flight, self.gap)
            if target > 1e-5:
                if self.flight < 96:
                    raise RuntimeError("No free flight before catch")
                self.caught = True
        self.hold = self.hold + 1 if self.caught and target > 0.01 else 0

    def step(self):
        if self.complete:
            raise RuntimeError("Coin skill already complete")
        # Measure the actual 60 Hz interval, including a perturbed start.
        previous = None if self.toss else self.coin.get_transforms()[0, :3].copy()
        self.command[0, self.ids] = self.commands[self.tick]
        self.hand.set_dof_position_targets(self.command, INDEX)
        for _ in range(8):
            self.clock += 1
            self.sim.simulate(STEP, self.clock * STEP)
            self.sim.fetch_results()
            self.pose = self.coin.get_transforms()[0]
            forces = np.linalg.norm(
                self.touch.get_contact_force_matrix(STEP)[0], axis=1
            )
            contacts = self.touch.get_contact_data(STEP)
            count = int(contacts[4].sum())
            self._check_contacts(count)
            if self.toss:
                self._toss(forces, count)
            else:
                self._roll(forces)
        if (
            previous is not None
            and np.linalg.norm(self.pose[:3] - previous) >= ROLL_STEP_M
        ):
            raise RuntimeError("Excessive coin travel in one roll frame")
        self.tick += 1
        self.show()
        if self.tick < len(self.commands):
            return False
        self._verify_end()
        self.complete = True
        return True

    def _verify_end(self):
        if self.toss:
            if (
                not self.caught
                or not self.launched
                or self.flight < 96
                or self.hold < 120
                or np.linalg.norm(self.coin.get_velocities()[0, :3]) >= 0.01
            ):
                raise RuntimeError("Coin did not settle on the receiving hand")
        else:
            # Screen right is -X in the default camera.
            delta = self.pose[0] - self.initial[0]
            travel = delta if self.direction == "left" else -delta
            if (
                self.reached != 4
                or self.flips != 3
                or self.hold < 120
                or travel < 0.070
                or (-1) ** self.route[-1] * self._normal_z() <= END_NORMAL_Z
            ):
                raise RuntimeError("Incomplete coin roll")
