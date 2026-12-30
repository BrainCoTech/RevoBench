"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'assemble_desktop_gpu'
RATE = 480
BODIES = ('keyed_dimm', 'gpu', 'cradle', 'pcie', 'power_button', 'base', 'rotor')
MASSES = {'keyed_dimm': 0.026000000536441803, 'gpu': 0.125, 'cradle': 0.23999999463558197, 'pcie': 0.07999999821186066, 'power_button': 0.014000000432133675, 'base': 0.5, 'rotor': 0.03999999910593033}
SCALES = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
PAIRS = (('keyed_dimm', 'gpu', 'power_button'), ('keyed_dimm', 'gpu', 'power_button'))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
PHYS = ('keyed_dimm', 'gpu', 'cradle', 'pcie', 'PowerUnit/power_cap', 'PowerUnit/base', 'PowerUnit/rotor')
FIXED = ('cradle', 'pcie')
STATIC = ('service_desktop',)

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
    signals=shape(e.data['device'],(e.n,18),'power and board velocities')
    travel,index,fan=signals[:,:3].T
    led=signals[:,3:6]
    # Switch state is sampled after every fetch. The original circuit updates at 60 Hz.
    ticks=np.arange(7,e.n,8)
    powered=(travel[ticks]>=.0034)&(index[ticks]>.15)
    edge=int(ticks[first(powered,'Power switch travel')])
    switch_load=force("power_button","right_index_DIP_Link")
    require(switch_load[edge]>.15,"Power index contact")
    require((np.abs(fan[:edge])<.3).all() and (led[:edge]==0).all(),"Power before actuation")
    require(len(ticks[ticks>=edge])>=30 and (travel[ticks[-30:]]<.001).all()
            and (index[ticks[-30:]]<.05).all(),"Power spring return")
    require((fan[ticks[-30:]]>.85*38).all() and (led[ticks[-30:]]>.95).all(),"Power fan and LEDs")
    results={}
    ref=e.pose[:,BODIES.index('base')]
    require(np.max(np.abs(ref[:,:3]-[0.,.535,.8225]))<1.e-4,"Chassis alignment")
    fixture=matrix(ref).transpose(0,2,1)
    observed=[]
    for j,name in enumerate(('keyed_dimm','gpu')):
        board=e.pose[:,j]
        mat=matrix(board)
        rotation=fixture@mat
        angle=Rotation.from_matrix(rotation).magnitude()
        p=local(board[:,None,:3],ref)[:,0]
        width=.0665 if j==0 else .046
        slot=np.array([0.,0.,.041] if j==0 else [.073,.033,.041])
        stock=np.array([0.,-.093,.061] if j==0 else [.024,-.203,.0275])
        ends=p[:,None,:]+rotation[:,None,:,0]*np.array([-width,width])[None,:,None]
        depth=slot[2]+.008-ends[:,:,2]
        fit=(np.abs(ends[:,:,1]-slot[1]).max(1)<(.0019 if j==0 else .002)) & (
             abs(p[:,0]-slot[0])<(.0016 if j==0 else .0019)) & (angle<np.deg2rad(3.5))
        seat=fit&(depth.min(1)>.0068)&(depth.max(1)<.0092)
        tips=local(e.tips[:,[0,1,5,6],:3],board)[:,:,0]
        f=np.stack([force(name,h+'_'+d+'_DIP_Link') for h in SIDES for d in ('thumb','index')],1)
        grip=(f.min(1)>.04)&(tips[:,:2].max(1)<-.020)&(tips[:,2:].min(1)>.020)
        hand=force(name,hand_links(e))
        support=force(name,"service_desktop" if j==0 else "pcie")
        cradle=support if j==0 else force(name,"cradle")
        origin=((abs(p[:,1]-stock[1])<.009)&(abs(p[:,2]-stock[2])<.006) if j==0
                else np.linalg.norm(p-stock,axis=1)<.009)
        carried=grip&(cradle<(.03 if j==0 else .04))&(support<(.03 if j==0 else .04))
        high=ends[:,:,2].min(1)>stock[2]+.014 if j==0 else p[:,2]>stock[2]+.025
        steps=np.arange(e.n)
        grabbed=first(grip&origin,name+' grasp')
        up=first((steps>grabbed)&carried&high&(abs(p[:,1]-stock[1])<(.023 if j==0 else .03)),name+' lift')
        moved=first((steps>up)&carried&(abs(p[:,1]-slot[1])<(.020 if j==0 else .025)),name+' transport')
        push=first((steps>moved)&grip&seat&(support>.35),name+' press')
        v=signals[:,6+j*6:12+j*6]
        quiet=seat&(hand<.025)&(support>.06)&(np.linalg.norm(v[:,:3],axis=1)<.005)&(np.linalg.norm(v[:,3:],axis=1)<.12)&(steps>push)
        before=tail_steps(quiet[ticks[ticks<edge]])
        final=tail_steps(quiet[ticks])
        require(before>=30 and final>=30,name+' released tail')
        require(seat[edge-1] and seat[-1] and seat[edge:].all(),name+' seat at power')
        if j==0:
            dimm_quiet,dimm_seat=quiet,seat
        else:
            require(tail_steps(dimm_quiet[ticks[ticks<grabbed]])>=30 and dimm_seat[grabbed:].all(),
                    "DIMM loosened during GPU installation")
        observed.append([grabbed,up,moved,push])
        results[name]=dict(grasp_step=grabbed,lift_step=up,transfer_step=moved,press_step=push,
                          press_contact_N=f[push].tolist(),press_seat_N=float(support[push]),
                          pre_power_mm=(depth[edge-1]*1000).tolist(),final_mm=(depth[-1]*1000).tolist(),
                          pre_power_quiet_ticks=before,final_quiet_ticks=final)
    require(observed[0][-1]<observed[1][0] and observed[1][-1]<edge,"Board installation order")
    return dict(boards=results,power_step=edge,travel_mm=float(travel.max()*1000),
                right_index_N=float(index[edge]),final_fan_rad_s=float(fan[-1]),led=led[-1].tolist())
