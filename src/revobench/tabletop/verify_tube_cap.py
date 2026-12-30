"""Replay the entire measured trajectory, including settling and release, at 480 Hz."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

from .safety import require, verify_hand_posture, verify_motion

TASK = 'rotate_tube_cap'
BODIES = ('object_0_centrifuge_15ml_screw/body_link', 'object_0_centrifuge_15ml_screw/cap_link')
VISIBLE = ('body_link', 'cap_link')
SCALES = (1.8, 1.8)
BOUNDS = [[[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518],
  [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259],
  [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259],
  [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662],
  [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794],
  [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179],
  [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]],
 [[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518],
  [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259],
  [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259],
  [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662],
  [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794],
  [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179],
  [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982],
  [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776],
  [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]]]
RATE = 480
TICKS = 21707
MODELS = Path(__file__).parents[1] / "models"
SIDES = ("left", "right")
WORKTOPS = ("desk", "Table")


@lru_cache
def expected_links():
    from pxr import Usd
    s = Usd.Stage.Open(str(MODELS / "tabletop_revotron_physics.usdc"))
    return frozenset(
        p.GetName() for p in s.GetPrimAtPath("/revotron_bimanual").GetChildren()
        if p.GetAttribute("physxContactReport:threshold").Get() == 0.
    )


@lru_cache
def commands():
    from pxr import Usd
    s = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    a = s.GetDefaultPrim().GetAttribute("jointTargetsRad")
    q = np.asarray(a.Get(), dtype=float).reshape(TICKS, 2, 28)
    q.flags.writeable = False
    return q


def limits(q, bounds, commanded=False):
    require(bounds.shape == (2, 28, 2) and np.isfinite(bounds).all()
            and np.all(bounds[..., 1] > bounds[..., 0]), "Invalid bounds")
    require(q.shape[1:] == (2, 28) and np.isfinite(q).all(), "Invalid joint samples")
    over = max(0., float((bounds[..., 0] - q).max()), float((q - bounds[..., 1]).max()))
    require(over == 0., f"Joint limit overrun {over} rad")
    if commanded:
        speed = float(np.max(abs(np.diff(q, axis=0))) * 60.)
        require(speed <= 2., f"Joint speed {speed} rad/s")
        return speed
    return over


def audit_contacts(rows, links):
    pair_depth = {}
    held = np.zeros((len(rows), len(VISIBLE), 2), bool)
    desk = np.zeros((len(rows), len(VISIBLE)), bool)
    touching = np.zeros((len(rows), len(VISIBLE), len(VISIBLE)), bool)
    count = 0
    for i, contacts in enumerate(rows):
        for a, b, kind, force, depth, *rest in contacts:
            require(len(rest) == 6 and kind in ("rigid","soft") and
                    np.isfinite([force, depth, *rest]).all(), "Invalid contact")
            key = (a, b, kind)
            pair_depth[key] = max(pair_depth.get(key, 0.), depth)
            count += 1
            if abs(force) < 1.e-6 and depth <= 0.:
                continue
            for item, other in ((a, b), (b, a)):
                if item not in VISIBLE:
                    continue
                j = VISIBLE.index(item)
                if other in links:
                    hand = int(other.startswith("right_") or other.endswith("_R"))
                    held[i, j, hand] = True
                elif other in WORKTOPS:
                    # The reported normal points toward actor 0. Retain the full
                    # pair list for verify_motion, including non-support contacts.
                    up = rest[-1] if item == a else -rest[-1]
                    desk[i, j] |= kind == "rigid" and force > 0. and force * up >= 1.e-6
                elif other in VISIBLE:
                    touching[i, j, VISIBLE.index(other)] = True
    return pair_depth, held, desk, touching, count


def verify(data):
    require(data["task"] == TASK and data["rate_hz"] == RATE and data["ticks"] == TICKS
            and tuple(data["body_order"]) == BODIES, "Wrong task, rate or bodies")
    n = TICKS * 8
    require(data["steps"] == n and len(data["contacts"]) == n
            and np.array_equal(data["step"], np.arange(1, n + 1)), "Missing 480 Hz sample")
    links = frozenset(data["robot_links"])
    require(links == expected_links() and links, "Incomplete reporting_links")
    b = np.asarray(data["bounds_rad"])
    require(np.array_equal(b, np.asarray(BOUNDS)), "Wrong RevoTron limits")
    q = np.asarray(data["command_rad"])
    require(np.array_equal(q, commands()), "Commands differ from motion layer")
    speed = limits(q, b, True)
    m = np.asarray(data["measured_rad"])
    require(len(m) == n, "Missing measured joints")
    over = limits(m, b)
    z = np.asarray(data["elbow_m"])
    require(z.shape == (n, 2) and np.isfinite(z).all() and (z > 0).all(), "Elbow evidence")
    hand = np.asarray(data["hand_xyzw"])
    require(hand.shape == (n, 2, 4), "Hand samples")
    posture = {s: verify_hand_posture(hand[:, h], s) for h,s in enumerate(SIDES)}
    pose = np.asarray(data["poses_m_xyzw"])
    require(pose.shape == (n,len(BODIES),7) and np.isfinite(pose).all() and
            np.allclose(np.linalg.norm(pose[...,3:],axis=2), 1, atol=1e-5), "Invalid body pose")
    depths, held, desk, touching, count = audit_contacts(data["contacts"], links)
    safety = verify_motion(float(z.max()), depths, links, worktops=WORKTOPS)
    safety.update(joint_overrun_480hz_rad=over, plan_speed_rad_s=speed,
                  command_overrun_rad=0., verify_hand_posture=posture,
                  reporting_links=sorted(links), samples_480hz=n, contacts=count)

    physics = measure(pose, held, desk, touching)
    return {"task": TASK, "physics_metrics": physics, "safety_metrics": safety}


@lru_cache
def joint():
    from pxr import Usd, UsdPhysics
    source = Usd.Stage.Open(str(MODELS / (TASK + "_physics.usdc")))
    j, = [p for p in source.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
    for i,n in enumerate(BODIES):
        require([str(t) for t in j.GetRelationship("physics:body"+str(i)).GetTargets()]
                == ["/Objects/"+n], "Cap joint body order")
    require(j.GetAttribute("physics:axis").Get() == "Z", "Cap axis")
    frames = []
    for i in range(2):
        q = j.GetAttribute("physics:localRot"+str(i)).Get()
        frames.append(Rotation.from_quat([*q.GetImaginary(),q.GetReal()]))
    lower,upper = (float(j.GetAttribute("physics:"+s+"Limit").Get()) for s in ("lower","upper"))
    return frames, lower, upper


def angle_degrees(poses):
    frames, lower, upper = joint()
    tube = Rotation.from_quat(poses[:,0,3:]) * frames[0]
    cap = Rotation.from_quat(poses[:,1,3:]) * frames[1]
    relative = (tube.inv() * cap).as_matrix()
    require(np.all(relative[:,2,2] > .99), "Cap axis misalignment")
    raw = np.rad2deg(np.unwrap(np.arctan2(relative[:,1,0],relative[:,0,0])))
    if np.isfinite([lower,upper]).all():
        target = max((lower-raw[0],upper-raw[0]),key=abs) / 2.
    else:
        target = 45.
    return raw-raw[0], float(target)


def measure(poses, held, desk, touching):
    angle, target = angle_degrees(poses)
    drift = np.linalg.norm(poses[:,0,:3]-poses[0,0,:3],axis=1)
    require(drift.max() <= .010, "Tube drift over 10 mm")
    peak = int(np.argmax(np.sign(target)*angle))
    require(0 < peak < len(angle)-RATE//2 and abs(angle[peak]-target)<=5., "Relative target angle")
    require(np.max(np.abs(angle[-RATE//2:])) <= 5., "Cap return hold")
    require((held[:peak,0,0] & held[:peak,1,1]).any(), "Missing tube or cap grip")
    return dict(target_deg=target, extremum_deg=float(angle[peak]), peak_step=peak+1,
                turn_error_deg=abs(float(angle[peak])-target), max_drift_mm=float(drift.max()*1000),
                return_max_deg=float(np.abs(angle[-RATE//2:]).max()), hold_s=.5,
                operation="relative rotation and return")
