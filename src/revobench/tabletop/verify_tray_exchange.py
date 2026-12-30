"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'proposal_100_balanced_tray_exchange'
RATE = 480
BODIES = ('tray', 'soupcan_1', 'meatcan_1')
MASSES = {'tray': 0.44999998807907104, 'soupcan_1': 0.3499999940395355, 'meatcan_1': 0.2800000011920929}
SCALES = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
PAIRS = (('tray', 'soupcan_1', 'meatcan_1'), ('tray', 'soupcan_1', 'meatcan_1'))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
PHYS = ('tray', 'soupcan_1', 'meatcan_1')
FIXED = ()
STATIC = ()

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
    x = np.asarray(x,dtype=np.float64)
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
    require(names == list(data["robot_links"]) + ["Table", *BODIES, *STATIC], "Actor order")
    require(data["hand_frames"] == [s + "_hand_base_link" for s in SIDES]
            and data["fingertip_links"] == [s + "_" + d + "_DIP_Link" for s in SIDES for d in DIGITS], "Link order")
    for b, m in MASSES.items():
        if b in FIXED: continue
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


def loads(e):
    # Sum compressive loads per actor pair and physical substep only once.
    x, y = np.minimum(e.a,e.b), np.maximum(e.a,e.b)
    keys = x*len(e.names)+y
    hits = np.flatnonzero(e.force>0.)
    order = hits[np.argsort(keys[hits],kind='stable')]
    key, pos = np.unique(keys[order],return_index=True)
    bypair = {}
    for item, rows in zip(key,np.split(order,pos[1:]),strict=True):
        a,b=divmod(int(item),len(e.names))
        bypair[e.names[a],e.names[b]]=rows
    def force(first, second):
        if isinstance(first,str): first=(first,)
        if isinstance(second,str): second=(second,)
        value=np.zeros(e.n)
        for (a,b),i in bypair.items():
            if (a in first and b in second) or (a in second and b in first):
                np.add.at(value,e.i[i],e.force[i])
        return value
    return force

def hand_links(e, prefix=""):
    return [n for n in e.data['robot_links'] if n.startswith(('left_', 'right_')) and n.startswith(prefix)]

def first(mask,label):
    ix = np.flatnonzero(mask)
    require(len(ix)>0, label)
    return int(ix[0])

def tail_steps(good):
    bad=np.flatnonzero(~good)
    return len(good)-int(bad[-1])-1 if len(bad) else len(good)


def check(e):
    force=loads(e)
    tray=e.pose[:,0]
    can=local(e.pose[:,1:,:3],tray)
    ref=can[0,:,:2]
    require(ref[0,0]<0<ref[1,0],"Initial sides")
    begin=first(e.phase=="transfer_weight","Exchange start")
    span=slice(begin,None)
    tilt=np.degrees(np.arccos(np.clip(matrix(tray[span])[:,2,2],-1.,1.)))
    require(np.all(tilt<10.),"Tray tilt")
    height=tray[span,2]-tray[0,2]
    require(height.min()>0 and not (force("Table","tray")[span]>0).any(),"Tray on desk")
    support=np.stack([force("tray",hand_links(e,s+"_"))[span]for s in SIDES],1)
    require((support.max(1)>0).all(),"Unsupported tray")
    require((can[span,:,2]>0).all(),"Can dropped")
    names=("soupcan_1","meatcan_1")
    grip=np.stack([force(n,hand_links(e))>0 for n in names],1)
    tray_load=np.stack([force(n,"tray") for n in names],1)
    for name in names:
        require(not (force("Table",name)[span]>0).any(),"Can dropped")
    require(not grip[span].all(1).any(),"Simultaneous manipulation")
    errors=np.linalg.norm(can[-1,:,:2]-ref[::-1],axis=1)
    require(np.all(errors<.020),"Can swap error")
    drift=np.zeros(2)
    events=[]
    for j,name in enumerate(names):
        held=grip[:,j]
        free=~held[begin:]
        transitions=np.diff(np.r_[0,free.astype(int),0])
        for lo,hi in zip(np.flatnonzero(transitions==1)+begin,np.flatnonzero(transitions==-1)+begin,strict=True):
            distance=np.linalg.norm(can[lo:hi,j,:2]-can[lo,j,:2],axis=1)
            drift[j]=max(drift[j],distance.max())
        require(drift[j]<=.020,"Non-operated can slide")
        require(np.all((held[span])|(can[span,j,2]<=can[0,j,2]+.020)),"Unheld can off tray")
        require(not held[-1] and tray_load[-1,j]>0,"Can not resting on tray")
    for suffix,j in [("rectangular",1),("round",0),("rectangular_back",1)]:
        mask=(e.phase=="transfer_"+suffix)&grip[:,j]&(tray_load[:,j]==0)
        events.append(first(mask,"Missing carried can "+suffix))
    require(begin<events[0]<events[1]<events[2],"Exchange order")
    return dict(exchange_start_step=begin,exchange_steps=e.n-begin,held_min_N=float(support.max(1).min()),
                min_lift_mm=float(1000*height.min()),max_tilt_deg=float(tilt.max()),transfer_steps=events,
                identity=list(names),end_error_mm=(errors*1000).tolist(),drift_mm=(drift*1000).tolist())
