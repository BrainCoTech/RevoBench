"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'chopsticks_transfer'
BODIES = ('chopstick_lower', 'chopstick_upper', 'tasting_saucer', 'sushi_piece', 'ceramic_bowl', 'chopstick_rest')
SCALES = [[1.0, 0.9999999999999999, 0.9999999999999999], [1.0, 0.9999999999999999, 0.9999999999999999], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
MASSES = {'chopstick_lower': 0.008999999612569809, 'chopstick_upper': 0.008999999612569809, 'tasting_saucer': 0.14000000059604645, 'sushi_piece': 0.029999999329447746, 'ceramic_bowl': 0.11999999731779099}
RATE = 480
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
PAIRS = (('chopstick_lower', 'chopstick_upper', 'tasting_saucer'), ('chopstick_lower', 'chopstick_upper', 'tasting_saucer'))
MODELS = Path(__file__).parents[1] / 'models'

def read_motion():
    from pxr import Usd
    s = Usd.Stage.Open(str(MODELS / (TASK + "_motion.usdc")))
    root = s.GetDefaultPrim()
    q = np.asarray(root.GetAttribute('jointTargetsRad').Get()).reshape(-1, 2, 28)
    labels = list(root.GetAttribute('phase').Get())
    require(len(q) == len(labels) and root.GetAttribute('rateHz').Get() == 60, "Invalid plan")
    return labels, q

@lru_cache
def expected_links():
    from pxr import Usd
    stage = Usd.Stage.Open(str(MODELS / 'tabletop_revotron_physics.usdc'))
    links = stage.GetPrimAtPath('/revotron_bimanual').GetChildren()
    return frozenset(p.GetName() for p in links if p.GetAttribute('physxContactReport:threshold').Get() == 0.)

def matrix(poses):
    return Rotation.from_quat(poses[:, 3:7]).as_matrix()

def local(points, pose):
    x = points - pose[:, None, :3]
    return np.einsum("nbi,nij->nbj", x, matrix(pose))

def shape(x, form, label):
    x = np.asarray(x)
    require(x.shape == form, "Incomplete " + label)
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite " + label)
    return x

def evidence(data):
    n = data["steps"]
    labels, q = read_motion()
    require(data["task"] == TASK and data["rate_hz"] == RATE and tuple(data["body_order"]) == BODIES, "Wrong trace schema")
    require(len(labels) == data["plan_ticks"] == data["ticks"] and n == 8*len(labels)
            and list(data["phase"]) == labels, "Incomplete run")
    links = frozenset(data["robot_links"])
    require(len(links) == 66 and links == expected_links(), "Incomplete robot reporting")
    names = data["actors"]
    require(names == list(data["robot_links"]) + ["Table", *BODIES], "Actor order")
    require(data["hand_frames"] == [s + "_hand_base_link" for s in SIDES]
            and data["fingertip_links"] == [s + "_" + d + "_DIP_Link" for s in SIDES for d in DIGITS], "Link order")
    for b, m in MASSES.items():
        require(np.isclose(data["masses_kg"][b], m, atol=1.e-6, rtol=0.), "Unexpected mass " + b)
    measured = shape(data["measured"], (n, 2, 28), "joints")
    cmd = shape(data["command"], (len(q), 2, 28), "commands")
    bounds = shape(data["bounds"], (2, 28, 2), "bounds")
    require(np.array_equal(cmd, q), "Motion does not match package")
    speed = float(np.max(np.abs(np.diff(q, axis=0))) * 60.)
    require(speed <= 2., "Joint speed")
    lo, hi = bounds.transpose(2, 0, 1)
    require(np.all(lo < hi) and np.all(q >= lo) and np.all(q <= hi), "Command overrun")
    over = float(max(0., (measured-hi).max(), (lo-measured).max()))
    require(over == 0., f"Measured overrun {over:.12g} rad")
    hand = shape(data["hand_xyzw"], (n, 2, 4), "palms")
    pose = shape(data["poses"], (n, len(BODIES), 7), "objects")
    tips = shape(data["fingertip_poses"], (n, 10, 7), "fingertips")
    for x in [pose, tips]:
        require(np.allclose(np.linalg.norm(x[:, :, 3:], axis=-1), 1., atol=1.e-5), "Bad pose")
    v = shape(data["velocity_m_s"], (n, 3), "velocity")
    elbow = shape(data["elbow_m"], (n, 2), "elbows")
    post = {s: verify_hand_posture(hand[:, h], s, min_down=0.0) for h, s in enumerate(SIDES)}
    c = shape(data["contacts"], (len(data["contacts"]), 12), "contacts")
    require(len(c) > 0, "Missing contacts")
    idx = c[:, :4].astype(int)
    require(np.array_equal(idx, c[:, :4]) and idx.min() >= 0 and idx[:, 0].max() < n
            and idx[:, 1:3].max() < len(names) and idx[:, 3].max() <= 1
            and np.all(c[:, 4] >= 0.) and np.all((c[:, 4] >= 1.e-6) | (c[:, 5] > 0.)), "Invalid contact points")
    tick, a, b, rubber = idx.T
    keys = ((a * len(names) + b) * 2 + rubber)
    peak = np.zeros(len(names)**2*2)
    np.maximum.at(peak, keys, c[:, 5])
    depths = {}
    for key in np.unique(keys):
        x, y = divmod(int(key)//2, len(names))
        depths[names[x], names[y], 'soft' if key % 2 else 'rigid'] = float(peak[key])
    safety = verify_motion(float(elbow.max()), depths, links, worktops=('Table', 'desk'))
    result = dict(safety=safety, posture=post, min_down=min(p["min_down"] for p in post.values()),
                  max_inward=max(p["max_inward"] for p in post.values()),
                  wrist_J5_J6_J7_deg=np.rad2deg(abs(measured[:, :, 4:7]).max(0)).tolist(),
                  command_overrun_rad=0., joint_overrun_480hz_rad=over, max_joint_speed_rad_s=speed,
                  substeps=n, contact_points=len(c))
    return SimpleNamespace(data=data, n=n, pose=pose, tips=tips, measured=measured, v=v,
                           phase=np.repeat(labels, 8), c=c, i=tick, a=a, b=b, pad=rubber.astype(bool),
                           force=c[:, 4], xyz=c[:, 6:9], normal=c[:, 9:12], names=names, report=result)

def pair(e, item):
    act = e.names.index(item)
    return np.where(e.a == act, e.b, np.where(e.b == act, e.a, -1))

def verify(data):
    e = evidence(data)
    return {**e.report, "physics": check(e)}


def loads(e, obj, group):
    """Sum positive normal loads, preserving the original 480 Hz time base."""
    actor = pair(e, obj)
    ids = [e.names.index(g) for g in group]
    select = np.isin(actor, ids)
    return np.bincount(e.i[select], weights=e.force[select], minlength=e.n)

def hand(e, side):
    return [link for link in e.data['robot_links'] if link.startswith(side + '_')]

def length(x):
    return np.linalg.norm(x, axis=-1)

def check(e):
    stats, checks = metrics(e)
    for reason, passed in checks.items():
        require(bool(passed), reason)
    return stats


def metrics(e):
    lower, upper, saucer, food, bowl, rest = BODIES
    lo, hi, plate, sushi, dish, rack = e.pose.transpose(1, 0, 2)
    centre = sushi[:, :3] + matrix(sushi)[:, :, 1]*.01225
    xy = length(centre[:, :2]-plate[:, :2])
    rel_z = centre[:, 2]-plate[:, 2]-.003
    angle = np.degrees(np.arccos(np.clip(matrix(plate)[:,2,2], -1., 1.)))
    rods = [lo, hi]
    ends = [x[:, :3] - .1175 * matrix(x)[:, :, 0] for x in rods]
    span = np.ptp(length(ends[0]-ends[1]))
    up = [x[:, 2]-x[0, 2] for x in [lo, hi, centre, plate]]
    lift = [float(a.max()) for a in up]
    lf, rt = hand(e, "left"), hand(e, "right")
    lower_force, upper_force = [loads(e,b,rt) for b in (lower, upper)]
    left_force = loads(e,saucer,lf)
    pinch = [loads(e,food,[b]) for b in (lower,upper)]
    direct = loads(e,food,e.data['robot_links'])
    tick = lambda v: v.reshape(-1,8).mean(axis=1)
    lifted = (tick(lower_force)>=.15) & (tick(upper_force)>=.15) & (up[0][7::8]>=.03) & (up[1][7::8]>=.03)
    pinched = (tick(pinch[0])>=.1) & (tick(pinch[1])>=.1) & (up[2][7::8]>=.03)
    digits = ('thumb','index','middle','ring','little')
    finger = [np.array([tick(loads(e,b,[n for n in rt if n.startswith('right_'+f+'_')])) > 0
                        for f in digits]) for b in (lower,upper)]
    separate = np.any(finger[0][:,None,:] & finger[1][None,:,:] & ~np.eye(5,dtype=bool)[:,:,None], axis=(0,1))
    no_table = tick(loads(e,saucer,['Table'])) == 0.
    sitting = tick(loads(e,food,[saucer])) > 0.
    in_air = ((up[3][7::8] >= .045) & (xy[7::8] <= .045) & (rel_z[7::8]>=.003)
              & (rel_z[7::8]<=.030) & (tick(pinch[0])<.05) & (tick(pinch[1])<.05)
              & (tick(left_force)>0.) & no_table & sitting)
    in_air &= np.cumsum(pinched)>0
    catch = np.flatnonzero(in_air)
    tail = slice(-160,None)
    omax = float(np.max(np.abs(e.measured[-1]-e.measured[0])))
    end_load = float((lower_force+upper_force+left_force+direct)[tail].max())
    dock = [float(length(x[-1,:3]-x[0,:3])) for x in rods]
    support = [bool(np.any(loads(e,b,[rest])[tail]>0)) for b in (lower,upper)]
    tilt = float(angle[-960:].max())
    stats = dict(lower_chopstick_lift_m=lift[0], upper_chopstick_lift_m=lift[1],
                 sushi_lift_m=lift[2], saucer_lift_m=lift[3], tip_gap_span_m=float(span),
                 both_sticks_held_frames=int(lifted.sum()), distinct_finger_frames=int((lifted&separate).sum()),
                 bilateral_sushi_pinch_frames=int(pinched.sum()), max_hand_sushi_force_n=float(direct.max()),
                 max_left_saucer_force_n=float(left_force.max()),midair_catch_frames=int(len(catch)),
                 midair_catch_ticks_60hz=catch.tolist(),final_food_xy_mm=float(xy[tail].max()*1000),
                 final_saucer_tilt_deg=tilt, final_hand_force_n=end_load, home_joint_err_rad=omax,
                 dock_distance_m=dock, tools_on_rest=support, food_contact_at_end=bool(sitting[-20:].any()))
    checks = {
        "Lower chopstick lift": lift[0]>=.065,
        "Upper chopstick lift": lift[1]>=.065,
        "Independent fingers": lifted.sum()>=60 and np.any(lifted & separate),
        "Tip gap": span>=.010,
        "Sushi lift": lift[2]>=.060,
        "Direct hand on food": direct.max()<.08,
        "Bilateral pinch": pinched.sum()>=25,
        "Saucer lift": lift[3]>=.060 and left_force.max()>=.30,
        "Midair catch": len(catch)>=15,
        "Settled food": xy[tail].max()<=.045 and .003<=rel_z[tail].mean()<=.030 and
                        length(np.ptp(centre[tail],axis=0))<=.005 and sitting[-20:].any(),
        "Level saucer": tilt<=10. and abs(up[3][-1])<=.012 and np.any(loads(e,saucer,['Table'])[tail]>0.),
        "Tools returned": all(support) and np.all([length(np.ptp(x[tail,:3],axis=0))<=.005 for x in rods]),
        "Withdraw both hands": end_load<.15 and omax<=.04,
    }
    return stats, checks
