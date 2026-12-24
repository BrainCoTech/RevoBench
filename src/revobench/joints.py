"""Read and edit the displayed RevoTron pose in the robot's joint coordinates."""

from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.spatial.transform import Rotation

from . import ROBOT
from .motion import checked_drag, forward
from .physics import joint_names


class JointModel(NamedTuple):
    parents: list[str]
    children: list[str]
    axes: np.ndarray
    zero: np.ndarray
    bounds: np.ndarray


@cache
def joint_model(side):
    # The visual scene has flat links. The physics asset supplies the two
    # mounting frames, signed axes and limits, including right-hand mirroring.
    asset = Usd.Stage.Open(str(Path(__file__).with_name("models") / "revotron_physics.usdc"))
    joints = asset.GetPrimAtPath("/revotron_bimanual/joints")
    parents, children, axes, zero, bounds = [], [], [], [], []

    def rotation(quat):
        return Rotation.from_quat([*quat.GetImaginary(), quat.GetReal()])

    for name in joint_names(side):
        joint = UsdPhysics.RevoluteJoint(joints.GetChild(name))
        parents.append(joint.GetBody0Rel().GetTargets()[0].name)
        children.append(joint.GetBody1Rel().GetTargets()[0].name)
        parent = rotation(joint.GetLocalRot0Attr().Get())
        child = rotation(joint.GetLocalRot1Attr().Get())
        # An empty axis token in the hand asset uses PhysX's X default.
        axis = joint.GetAxisAttr().Get() or "X"
        axes.append(child.apply(np.eye(3)["XYZ".index(axis)]))
        zero.append((parent * child.inv()).as_matrix())
        bounds.append([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()])
    return JointModel(parents, children, np.array(axes), np.array(zero), np.array(bounds))


def joint_angles(stage, side):
    robot = stage.GetPrimAtPath(ROBOT)
    parents, children, axes, zero, _ = joint_model(side)
    cache = UsdGeom.XformCache()
    frames = {
        name: np.asarray(cache.GetLocalToWorldTransform(robot.GetChild(name)))[:3, :3].T
        for name in set(parents + children)
    }
    local = np.array([frames[p].T @ frames[c] for p, c in zip(parents, children)])
    turns = Rotation.from_matrix(zero.transpose(0, 2, 1) @ local).as_rotvec()
    return np.degrees(np.sum(turns * axes, axis=1))


def begin_stroke(stage, layer, side, hand):
    """Use the current pose as the reference for an entire multi-column stroke."""
    robot = stage.GetPrimAtPath(ROBOT)
    cache = UsdGeom.XformCache()
    model = joint_model(side)
    indices = slice(7, None) if hand else slice(7)
    initial = joint_angles(stage, side)[indices]
    axes = model.axes[indices]
    moved = [robot.GetChild(name) for name in model.children[indices]]
    n = len(moved)
    if not hand:
        moved.extend(p for p in robot.GetChildren() if p.GetName().startswith(side + "_"))
    world = np.array([cache.GetLocalToWorldTransform(p) for p in moved]).transpose(0, 2, 1)
    # Keep the first link of each chain in world space. Every joint in
    # revotron_physics pivots at its child link's origin.
    chains = (slice(0, 5), *(slice(i, i + 4) for i in range(5, 21, 4))) if hand else (slice(7),)
    links = world[:n].copy()
    for chain in chains:
        poses = links[chain]
        poses[1:] = np.linalg.inv(poses[:-1]) @ poses[1:]
    if not hand:
        attached = np.linalg.inv(world[n - 1]) @ world[n:]

    def solve(degrees):
        delta = np.radians(degrees - initial)
        poses = [forward(links[s], axes[s], delta[s]) for s in chains]
        if not hand:
            poses.append(poses[0][-1] @ attached)
        return np.concatenate(poses)

    apply = checked_drag(stage, layer, robot, cache, moved, n, solve, initial, 1)
    low, high = model.bounds[indices].T
    accepted = initial.copy()

    def draw(columns, levels):
        target = accepted.copy()
        target[columns] = low[columns] + np.clip(levels, 0, 1) * (high - low)[columns]
        if not apply(target):
            return False
        accepted[:] = target
        return True

    return draw
