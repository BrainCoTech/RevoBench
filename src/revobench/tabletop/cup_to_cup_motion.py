"""Fixed-start IK for the two RevoTron arms, in Manipulation.joint_names order."""

import numpy as np

from .safety import require
from .verify_cup_to_cup import HZ, MODELS, SUBSTEPS, TASK

PHASES = (
    (100, "Approach"),
    (156, "Lower hands"),
    (194, "Grip cups"),
    (204, "Hold"),
    (266, "Lift"),
    (330, "Bring rims together"),
    (434, "Pour"),
    (466, "Catch"),
    (570, "Right the cups"),
    (634, "Separate"),
    (712, "Lower cups"),
    (724, "Set down"),
    (767, "Release"),
    (928, "Withdraw"),
    (1088, "Settle"),
)


def plan(robot):
    # The layer contains only joint references. Each hand straddles the wall
    # with the thumb opposing the other four pads. Roll the left wrist about
    # the grasp and gently level the loaded receiver on the outward stroke.
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    targets = stage.GetDefaultPrim().GetAttribute("jointTargetsRad").Get()
    commands = np.asarray(targets).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(len(commands) == PHASES[-1][0], "Incomplete drive sequence")
    require(np.all((low <= commands) & (commands <= high)), "Joint limit")
    require(np.allclose(commands[[0, -1]], robot.home, atol=3e-5), "Unexpected start or end")
    require(np.abs(np.diff(commands, axis=0)).max() * HZ / SUBSTEPS < 2, "Joint speed")
    labels = []
    for end, label in PHASES:
        labels.extend([label] * (end - len(labels)))
    return list(zip(labels, commands.reshape(-1, 56), strict=True))
