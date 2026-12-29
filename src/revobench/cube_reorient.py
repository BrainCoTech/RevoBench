"""A free 57 mm puzzle in the right palm, with passive internal rails."""

import os
from math import isfinite
from pathlib import Path
from random import choice, randrange

import numpy as np
from scipy.spatial.transform import Rotation

from . import cube_solver as solver
from .cube_arms import ArmSway
from .cube_policy import CUBE_OFFSET, HAND_INIT, PALM_OFFSET, CubePolicy
from .physics import BODY, STEP, show_pose
from .tabletop.safety import RIGID_MM

# Palm up and forward, with the elbow 95 mm outboard of the right shoulder.
ARM = [1.532693, -1.210647, -1.226756, -1.99843, -1.843986, -0.282764, 0.59133]
CANON = Rotation.from_euler("y", -105, degrees=True)
ONE = np.array([0], np.int32)
# Scale the position lead to match the teacher's slower thumb and lateral
# joints and faster finger flexion.
LEAD = np.r_[[0.42] * 5, [0.42, 1.35, 1.35, 1.35] * 4]
TICKS = 5  # 60 Hz finger feedback between policy observations


def checkpoint():
    override = os.getenv("REVOBENCH_CUBE_TEACHER")
    if override:
        return Path(override).expanduser()
    return Path(__file__).with_name("policies") / "cube_reorient" / "teacher.pt"


def contact_materials(sim):
    """Keep the puzzle's pair coefficients without scaling robot self-contact."""
    from pxr import Usd, UsdUtils

    # Previously all robot shapes had friction 35 to get 35 * 0.02 at the
    # puzzle. That also made opposing fingertips stick, destabilizing PhysX.
    # Max takes precedence over the robot's average mode. Keep the original
    # cubelet/cubelet (0.02²) and cubelet/table (0.02 * 14/12) values.
    stage = UsdUtils.StageCache.Get().Find(sim.sid)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for path, static, dynamic in (
            ("/CubeMaterial", 0.0004, 0.0004),
            ("/Table/Surface", 0.28, 0.24),
        ):
            material = stage.GetPrimAtPath(path)
            material.GetAttribute("physics:staticFriction").Set(static)
            material.GetAttribute("physics:dynamicFriction").Set(dynamic)
            material.GetAttribute("physxMaterial:frictionCombineMode").Set("max")
    sim.set_hand_friction(0.70, 0.70)


class SingleCube:
    # A decomposed palm leaves clearance for the thumb's opposition joint.
    robot = "revotron_cube"
    actions = ("Scramble", "Solve")
    target = "cube_right"
    # These select reset configurations only. Every solve starts from measured poses.
    examples = ((2, 2), (136, 2), (164, 2), (309, 2), (473, 3), (554, 3), (617, 2))
    # World yaw, local rotation of the whole puzzle and drop from the
    # nominal palm offset. Only the initial grip depends on this table.
    placements = {
        (2, 2): (-80, "y", -90, 0.007),
        (136, 2): (-79, "z", 90, 0.007),
        (164, 2): (-78.5, "z", 0, 0.007),
        (309, 2): (-76, "z", 0, 0.007),
        (473, 3): (-83, "z", 180, 0.007),
        (554, 3): (-78, "z", 0, 0.0058),
        (617, 2): (-79.125, "z", 0, 0.007),
    }
    depth = 0

    def __init__(self, sim):
        from pxr import PhysicsSchemaTools

        self.sim = sim
        # A yielding cradle lets the cube displace the fingers on a regrasp.
        # Keep the drive time constant, with less torque against a blocked pad.
        ids = sim.ids[1, 7:]
        stiffness = sim.hand.get_dof_stiffnesses().copy()
        damping = sim.hand.get_dof_dampings().copy()
        velocity = sim.hand.get_dof_max_velocities().copy()
        stiffness[0, ids] *= 0.012
        damping[0, ids] *= 0.012
        velocity[0, ids] = 5.0
        sim.hand.set_dof_stiffnesses(stiffness, ONE)
        sim.hand.set_dof_dampings(damping, ONE)
        sim.hand.set_dof_max_velocities(velocity, ONE)
        self.cube = cube = sim.view.create_articulation_view("/Cube")
        meta = cube.shared_metatype
        names = ("core", *solver.FACE_NAMES, *solver.BALL_NAMES)
        self.cubelets = {PhysicsSchemaTools.sdfPathToInt("/Cube/" + n) for n in names[1:]}
        self.order = [meta.link_names.index(n) for n in names]
        self.model = sim.stage.GetPrimAtPath("/World/Objects/cube_right")
        self.parts = [self.model.GetChild(n) for n in names[1:]]
        self.palm = sim.meta.link_names.index("right_hand_base_link")
        contact_materials(sim)
        dofs = cube.get_dof_positions()
        cube.set_dof_armatures(np.full_like(dofs, 0.0001), ONE)
        cube.set_dof_dampings(np.full_like(dofs, 0.0005), ONE)
        cube.set_dof_friction_coefficients(np.full_like(dofs, 0.0012), ONE)
        self.torque = np.zeros((1, 27, 3), np.float32)
        fingers = ("thumb", "index", "middle", "ring", "little")
        pads = [
            f"{BODY}/right_{finger}_{j}_Link" for finger in fingers for j in ("MCP", "PIP", "DIP")
        ]
        pads.append(f"{BODY}/right_hand_base_link")
        self.contacts = sim.view.create_rigid_contact_view(
            [f"/Cube/{n}" for n in names[1:]], [pads] * 26
        )

    def poses(self):
        return self.cube.get_link_transforms()[0, self.order]

    def show(self):
        poses = self.poses()
        world = solver.world_rotations(poses)
        show_pose(self.model, poses[0])
        inv = world[0].inv()
        xyz = inv.apply(poses[1:, :3] - poses[0, :3])
        for part, pose in zip(self.parts, np.c_[xyz, (inv * world[1:]).as_quat()]):
            show_pose(part, pose)

    def check_cube_contacts(self):
        # A later quarter-turn alignment can hide a single bad substep.
        # Inspect every contact point, even when its normal impulse was zero.
        headers, points = self.sim.sim.get_contact_report()
        for h in headers:
            if h.actor0 not in self.cubelets or h.actor1 not in self.cubelets:
                continue
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                depth = -1000 * points[j].separation
                if not isfinite(depth) or depth > RIGID_MM:
                    raise RuntimeError(f"Cubelet penetration ({depth:.4f} mm)")

    def before_step(self):
        if self.sim.clock:
            self.check_cube_contacts()
        # The nearest permitted rail aligns one local axis with a core axis.
        # The guide resists off-axis tilt only. Internal torques sum to zero.
        frames = solver.world_rotations(self.poses()).as_matrix()
        local = frames[0].T @ frames[7:]
        row, col = divmod(np.abs(local).reshape(20, 9).argmax(1), 3)
        axis = local[np.arange(20), :, col]
        dot = axis[np.arange(20), row]
        tilt = np.arccos(np.minimum(np.abs(dot), 1))
        speed = self.cube.get_link_velocities()[0, self.order, 3:]
        if not np.isfinite(speed).all():
            raise RuntimeError("Invalid PhysX cube velocity")
        relative = speed[1:] - speed[0]
        norm = np.linalg.norm(relative, axis=1, keepdims=True)
        tau = -0.001 * np.tanh(norm / 0.15) * relative / np.maximum(norm, 1e-6)
        active = tilt > np.deg2rad(2)
        if active.any():
            guide = np.eye(3)[row[active]] * np.sign(dot[active, None])
            u = np.cross(axis[active], guide) @ frames[0].T / np.sin(tilt[active, None])
            rate = (relative[6:][active] * u).sum(1)
            mag = 0.20 * (tilt[active] - np.deg2rad(2)) - 0.0012 * rate
            tau[6:][active] += np.clip(mag, 0, 0.06)[:, None] * u
        self.torque[0, self.order[1:]] = tau
        self.torque[0, self.order[0]] = -tau.sum(0)
        self.cube.apply_forces_and_torques_at_position(None, self.torque, None, ONE, True)

    def reset(self, seed, steps=3):
        sim = self.sim
        self.seed = seed
        home = sim.home.copy()
        home[0, :4] = ARM[:4]
        home[1] = np.r_[ARM, HAND_INIT]
        q = np.empty((1, 56), np.float32)
        q[0, sim.ids] = home
        sim.hand.set_dof_positions(q, ONE)
        sim.hand.set_dof_velocities(0 * q, ONE)
        sim.hand.set_dof_position_targets(q, ONE)
        palm = sim.palms(home)[1]
        center = palm[:3, 3] + palm[:3, :3] @ (PALM_OFFSET + CUBE_OFFSET)
        # Release just above the cradle to reduce the initial impact.
        preset = None if self.depth else (seed, steps)
        yaw, axis, spin, drop = self.placements.get(preset, (-80, "z", 0, 0.007))
        center[2] -= drop
        orient = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler(
            "y", -15, degrees=True
        )
        # Rotate the entire puzzle, preserving the scrambled facelets. Start
        # the two-turn demonstration with its first face already accessible.
        if spin:
            orient = orient * Rotation.from_euler(axis, spin, degrees=True)
        self.cube.set_root_transforms(np.r_[center, orient.as_quat()][None].astype("f"), ONE)
        self.cube.set_root_velocities(np.zeros((1, 6), np.float32), ONE)
        state = solver.scramble(seed, steps)
        dofs = solver.dof_positions(state, self.cube.shared_metatype.dof_names)[None]
        self.cube.set_dof_positions(dofs, ONE)
        self.cube.set_dof_velocities(0 * dofs, ONE)
        for _ in range(12):
            yield sim.step(home, "Settling in palm")
        self.check_cube_contacts()
        if solver.to_facelets(solver.read_state(self.poses())) != solver.to_facelets(state):
            raise RuntimeError("Scramble slipped")

    def position(self, root):
        palm = self.sim.hand.get_link_transforms()[0, self.palm]
        if not np.isfinite(root).all():
            raise RuntimeError("Invalid PhysX cube pose")
        pos = solver.world_rotations(palm).inv().apply(root[:3] - palm[:3]) - PALM_OFFSET
        if root[2] <= 0.90 or np.linalg.norm(pos - CUBE_OFFSET) >= 0.15:
            raise RuntimeError("Cube slipped")
        return pos

    def observe(self):
        poses = self.poses()
        state = solver.read_state(poses)
        pos = self.position(poses[0])
        palm = self.sim.hand.get_link_transforms()[0, self.palm]
        quat = (
            CANON * Rotation.from_quat(palm[3:]).inv() * Rotation.from_quat(poses[0, 3:])
        ).as_quat()
        return pos, np.roll(quat, 1), state

    def run(self, sim, index):
        if index == 0:
            start = (randrange(2**32), self.depth) if self.depth else choice(self.examples)
            yield from self.reset(*start)
            return
        command = sim.hand.get_dof_positions()[0, sim.ids].astype(float)
        policy = CubePolicy(checkpoint(), command[1, 7:], sim.bounds[1, 7:])
        arms = [ArmSway(sim, i, command[i, :7], self.seed) for i in range(2)]
        ids = sim.ids[1, 7:]
        limits = sim.bounds[1, 7:].T
        touched = frames = 0

        def advance(label):
            nonlocal touched, frames
            sim.step(command, label)
            self.position(self.cube.get_root_transforms()[0])
            force = self.contacts.get_contact_force_matrix(STEP)
            touched += np.linalg.norm(force) > 0.05
            frames += 1
            return label

        pos, quat, state = self.observe()
        self.tracker = plan = solver.Tracker(state, quat)
        # Short sequences benefit from averaging over equivalent center phases.
        # For longer solves, use the native stream with more frequent regrasping.
        short = len(plan.plan) <= 3
        patience = 65 if short else 45
        release = 0
        for step in range(1200 if short else 1800):
            if step:
                pos, quat, state = self.observe()
                plan.update(state, quat)
            if plan.solved:
                break
            q = sim.hand.get_dof_positions()[0, ids]
            if plan.stalled(state, quat, patience):
                if plan.solved:
                    break
                policy.restart(q, 2 if short else 4)
                release = 0 if short else 4
            goal = policy.infer(q, pos, plan.features(quat, state), average_phases=short)
            if release:
                # Ease the fingers towards the cradle while the LSTM warms up.
                goal = q + 0.10 * (HAND_INIT - q)
                release -= 1
            move = "Turn" if plan.turning else "Flip"
            label = f"{plan.index + 1}/{len(plan.plan)}  ·  {move} {solver.FACE_LETTERS[plan.face]}"
            prev = command[:, :7].copy()
            target = np.array([arm.next_pose((step + 1) * TICKS / 60) for arm in arms])
            for tick in range(1, TICKS + 1):
                command[:, :7] = prev + (target - prev) * (tick / TICKS)
                q = sim.hand.get_dof_positions()[0, ids].astype(float)
                lead = np.clip(LEAD * (goal - q), -1, 1)
                command[1, 7:] = np.clip(q + lead, limits[0] + 0.02, limits[1] - 0.02)
                # Limit the four lateral targets as adjacent fingers trade support.
                command[1, 12::4] *= 0.82
                yield advance(label)
        else:
            raise RuntimeError("Move timed out")
        command[1, 7:] = sim.hand.get_dof_positions()[0, ids]
        for _ in range(30):
            yield advance("Checking all six faces")
        self.check_cube_contacts()
        if (
            touched < 0.75 * frames
            or solver.to_facelets(self.observe()[2]) != solver.SOLVED_FACELETS
        ):
            raise RuntimeError("Incomplete solve")
