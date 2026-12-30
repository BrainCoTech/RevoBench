"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'open_laptop'
RATE = 480
BODIES = ('displayer', 'base')
MASSES = {}
SCALES = [[1.0, 1.000000004730525, 1.0000000047305249], [1.0, 1.0, 1.0]]
KINEMATIC = ()
PAIRS = (('displayer', 'base'), ('displayer', 'base'))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')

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
    c = shape(data["contacts"], (len(data["contacts"]), 13), "contacts")
    require(len(c) > 0, "Missing contacts")
    idx = c[:, :4].astype(int)
    require(np.array_equal(idx, c[:, :4]) and idx.min() >= 0 and idx[:, 0].max() < n
            and idx[:, 1:3].max() < len(names) and idx[:, 3].max() <= 1
            and np.all(c[:, 4] >= 0.) and np.all((c[:, 4] >= 1.e-6) | (c[:, 5] > 0.)), "Invalid contact points")
    tick, a, b, rubber = idx.T
    require(np.all(np.isin(c[:, 12], [0, 1])), "Invalid collider evidence")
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


@lru_cache
def mechanism():
    from pxr import Usd, UsdPhysics
    s = Usd.Stage.Open(str(MODELS/(TASK+"_physics.usdc")))
    require({p.GetName() for p in s.GetPseudoRoot().GetChildren()}=={"Table","Objects"} and
            not s.GetPrimAtPath("/support"), "External support")
    joints = [p for p in s.Traverse() if p.IsA(UsdPhysics.Joint)]
    require(len(joints)==1 and joints[0].IsA(UsdPhysics.RevoluteJoint), "Fixed laptop or wrong hinge")
    for p in s.Traverse():
        if p.HasAPI(UsdPhysics.CollisionAPI):
            require(any(p.GetPath().HasPrefix(root) for root in
                        ("/Table","/Objects/displayer","/Objects/base")), "Foreign collider")
    joint = joints[0]
    require(joint.GetAttribute("physics:axis").Get()=="X" and
            joint.GetAttribute("drive:angular:physics:stiffness").Get()==0. and
            not joint.GetAttribute("drive:angular:physics:targetVelocity").Get(), "Powered hinge")
    require([str(joint.GetRelationship("physics:body"+str(i)).GetTargets()[0])
             for i in (0,1)]==["/Objects/base","/Objects/displayer"], "Hinge attachment")
    for name in BODIES:
        p = s.GetPrimAtPath("/Objects/"+name)
        require(p.HasAPI(UsdPhysics.RigidBodyAPI) and not p.GetAttribute("physics:kinematicEnabled").Get()
                and not p.GetAttribute("physxRigidBody:disableGravity").Get(), "Mounted or weightless laptop")
    initial = -np.deg2rad(joint.GetAttribute("state:angular:physics:position").Get())
    require(0 <= initial <= .05, "Pre-opened lid")
    return float(initial)


def check(e):
    alpha = shape(e.data["hinge_rad"], (e.n,), "hinge")
    initial = float(e.data["initial_hinge_rad"])
    reset = mechanism()
    require(0 <= initial <= .05 and -1.e-4 <= alpha[0] <= .05, "Pre-opened lid")
    start = e.phase == "unassisted"
    require(start[0] and start.sum()>=8 and np.max(alpha[start])<=.05, "Pre-opened lid")
    display,base = e.pose[:,0],e.pose[:,1]
    rb = matrix(base)
    rel = rb.transpose(0,2,1) @ matrix(display)
    angle_pose = np.deg2rad(91)-np.arctan2(rel[:,2,1],rel[:,1,1])
    require(abs(alpha-angle_pose).max()<.01, "Hinge and poses disagree")
    pivot = base[:,:3]+rb@np.array([-.1263599,.225649,.0003764])
    require(np.max(np.linalg.norm(display[:,:3]-pivot,axis=1)) < .001, "Broken hinge")
    selected = pair(e,"displayer")
    support = pair(e,"base")
    names = e.names
    robot = (e.a < 66) | (e.b < 66)
    require(not np.any(start[e.i] & robot & ((selected>=0)|(support>=0))), "Supported start")
    require(not np.any(start[e.i] & (selected>=0) & (selected!=names.index("base"))), "Supported start")
    touch = np.isin(selected,[i for i,name in enumerate(names) if name.startswith("right_")]) & (e.force>0)
    seek = np.isin(e.phase, ["probe","pry"])
    contact = touch & seek[e.i] & (alpha[e.i] <= .075)
    require(contact.any(), "No pry contact")
    ix=e.i[contact]
    where=local(e.xyz[contact,None,:],display[ix])[:,0]
    require(np.any((where[:,2] >= .210)&(where[:,1] < .009)), "Not at leading edge")
    require(alpha[:ix.min()+1].max() <= .05 and alpha[seek].max() > .08, "No unassisted pry")
    during = touch & (alpha[e.i]>.08) & (alpha[e.i]<1.309)
    require(during.any() and np.ptp(alpha[e.i[during]])>.5, "No sustained lid guidance")
    xy = np.linalg.norm(base[:,:2]-base[0,:2],axis=1)
    require(xy.max()<=.030, "Base displacement")
    feet = np.array([[x,y,-.00647303] for x in (-.135,.135) for y in (.027,.199)])
    height = base[:,2,None]+rb[:,2,:]@feet.T-.8225
    require(np.max(np.abs(height)) <= .002 and np.min(rb[:,2,2])>.995, "Base lift")
    desk = (support==names.index("Table")) & (e.force>0)
    require(desk.any(), "No table support")
    observed = np.unique(e.i[desk])
    require(np.diff(np.r_[-1,observed,e.n]).max()<=8, "Base lost table support")
    loads = np.zeros(e.n)
    hand = robot & ((selected>=0) | (support>=0))
    np.add.at(loads,e.i[hand],e.force[hand])
    tail = slice(-30*8,None)
    require(np.all(np.isin(e.phase[tail],["free","withdraw"])), "Missing released frames")
    require(alpha[tail].min()>=1.309, "Insufficient opening")
    require(np.ptp(alpha[tail]) < .0873, "Lid drift")
    require(loads[tail].max() < .15, "Hand force after release")
    return dict(reset_rad=reset, initial_rad=initial, unassisted=True, pry_points=int(len(ix)),
                first_pry_step=int(ix.min()), first_pry_angle=float(alpha[ix.min()]),
                max_xy_mm=float(xy.max()*1000), max_abs_foot_gap_mm=float(np.max(abs(height))*1000),
                supported_steps=int(len(observed)), max_rad=float(alpha.max()),
                tail_frames=30, tail_min_rad=float(alpha[tail].min()),
                tail_range_rad=float(np.ptp(alpha[tail])), tail_peak_N=float(loads[tail].max()))
