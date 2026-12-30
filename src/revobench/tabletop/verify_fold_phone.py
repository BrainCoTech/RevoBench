"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'fold_phone'
RATE = 480
BODIES = ('object_0_huawei_phone/E_left_3', 'object_0_huawei_phone/E_Right_59', 'object_0_huawei_phone/E_body_5')
MASSES = {}
SCALES = [[1.2000000476837158, 1.2000000476837158, 1.2000000476837158], [1.2000000476837158, 1.2000000476837158, 1.2000000476837158], [1.2000000476837158, 1.2000000476837218, 1.2000000476837218]]
PAIRS = (('object_0_huawei_phone/E_left_3', 'object_0_huawei_phone/E_Right_59', 'object_0_huawei_phone/E_body_5'), ('object_0_huawei_phone/E_left_3', 'object_0_huawei_phone/E_Right_59', 'object_0_huawei_phone/E_body_5'))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
JOINTS = ('RevoluteJoint_Huawei_Mate01_X5_left', 'RevoluteJoint_Huawei_Mate01_X5_right')
ART_PATH = '/Objects/object_0_huawei_phone/E_body_5'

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


def articulated(e, n):
    require(tuple(e.data['joints']) == JOINTS, "Wrong joint order")
    h = shape(e.data['hinge_rad'], (e.n,n), "hinges")
    dh = shape(e.data['hinge_velocity'], (e.n,n), "hinge rates")
    vel = shape(e.data['object_velocity'],(e.n,len(BODIES),6),"object velocities")
    require(all(np.isfinite(e.data['masses_kg'][b]) and e.data['masses_kg'][b]>0. for b in BODIES), "Nonphysical mass")
    return h, dh, vel

def check(e):
    h, dh, vel = articulated(e, 2)
    close = np.array([1.45, -1.45])
    closed = np.max(abs(h-close),axis=1)<.18
    opened = np.max(abs(h),axis=1)<.18
    require(closed[0] and np.max(abs(np.asarray(e.data["initial_hinge_rad"])-close)) < 1.e-5,
            "Phone not initially closed")
    sweep = np.ptp(h,axis=0)
    require(sweep.min() >= 1., "Insufficient hinge travel")
    require(opened.any(), "Phone not opened")
    hand = np.zeros((e.n,3))
    table = np.zeros(e.n)
    for j, body in enumerate(BODIES):
        other = pair(e,body)
        mask = (other>=0) & (other<66)
        np.add.at(hand[:,j],e.i[mask],e.force[mask])
        mask = other==e.names.index("Table")
        np.add.at(table,e.i[mask],e.force[mask])
    require((hand[:,:2].max(0)>.1).all(), "Missing designated shell contact")
    require(table[:240].max() > 0., "No initial table support")
    z = e.pose[:,2,2]-e.pose[0,2,2]
    supported = (hand.sum(1)>.1) & (table==0.)
    first_open = int(np.flatnonzero(opened)[0])
    lifted = np.flatnonzero((np.arange(e.n) > first_open) & opened & supported &
                            (z >= .030) & ((e.pose[:,:2,2]-e.pose[0,:2,2]).min(1)>=.030))
    require(len(lifted)>0, "No supported lift after opening")
    require(lifted[0] < e.n-240 and closed[-240:].all(), "Missing closed return")
    tail = slice(-30*8,None)
    require(table[tail].reshape(-1,8).max(1).min()>0. and abs(z[tail]).max()<.001, "Phone not on table")
    f = float(hand[tail].sum(1).max())
    v = float(np.linalg.norm(vel[tail,:,:3],axis=2).max())
    w = float(np.linalg.norm(vel[tail,:,3:],axis=2).max())
    speed = float(max(abs(dh[tail]).max(), abs(np.diff(h[tail],axis=0)).max()*RATE))
    require(f < .15, "Final hand force")
    require(v < .025, "Final linear speed")
    require(w < .15, "Final angular speed")
    require(speed < .15, "Final hinge speed")
    return dict(sweep_rad=sweep.tolist(),initial=h[0].tolist(),final=h[-1].tolist(),
                opened_step=first_open,lifted_step=int(lifted[0]),supported_lift_mm=float(z[lifted].max()*1000),
                shell_force_N=hand.max(0).tolist(),final_frames=30,hand_N=f,linear_m_s=v,
                angular_rad_s=w,hinge_rad_s=speed)
