"""Replay the same checks on measured 480 Hz poses and PhysX point reports."""
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import require, verify_motion, verify_hand_posture

TASK = 'sop_module_repair'
RATE = 480
BODIES = ('base', 'test_button', 'carriage', 'screw', 'cover', 'faulty_module', 'parts_tray', 'healthy_module', 'tool_rack', 'body', 'power_button', 'spindle', 'bridge', 'near_arm', 'far_arm')
MASSES = {'base': 3.0, 'test_button': 0.014000000432133675, 'carriage': 0.03999999910593033, 'screw': 0.04500000178813934, 'cover': 0.054999999701976776, 'faulty_module': 0.03500000014901161, 'parts_tray': 1.2000000476837158, 'healthy_module': 0.03500000014901161, 'tool_rack': 1.2000000476837158, 'body': 0.20000000298023224, 'power_button': 0.012000000104308128, 'spindle': 0.029999999329447746, 'bridge': 0.026000000536441803, 'near_arm': 0.014000000432133675, 'far_arm': 0.014000000432133675}
SCALES = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
PAIRS = (('base', 'test_button', 'cover', 'body', 'power_button', 'spindle', 'bridge', 'near_arm', 'far_arm'), ('base', 'test_button', 'cover', 'body', 'power_button', 'spindle', 'bridge', 'near_arm', 'far_arm'))
SIDES = ('left', 'right')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'little')
PHYS = ('device/base', 'device/test_button', 'device/carriage', 'device/screw', 'cover', 'faulty_module', 'parts_tray', 'healthy_module', 'tool_rack', 'electric_screwdriver/body', 'electric_screwdriver/power_button', 'electric_screwdriver/spindle', 'tweezers/bridge', 'tweezers/near_arm', 'tweezers/far_arm')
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
    turn,depth,switch,spin,j1,j2,button,index,led,direction=shape(e.data["device"],(e.n,10),"tool states").T
    force=loads(e)
    hands=hand_links(e)
    thumbs=hand_links(e,"left_thumb_")+hand_links(e,"right_thumb_")
    driver_force=force("power_button",thumbs)
    index_force=force("test_button",hand_links(e,"right_index_"))
    blade=force("spindle","screw")
    cover,red,tray,green,driver,tweezer=(e.pose[:,b,:3] for b in [4,5,6,7,9,12])
    rise=lambda v: v[:,2]-v[0,2]
    norm=lambda x:np.linalg.norm(x,axis=-1)
    xy=lambda x,y:norm(x[...,:2]-y[...,:2])
    support=tray[0,:2]+[0.,.058]
    faulty_bin=tray[0,:2]+[.015,-.072]
    jaw=.5*(np.maximum(0.,j1)+np.maximum(0.,-j2))
    forward=direction==1
    reverse=direction==-1
    cut=first(reverse,'Missing driver reversal')
    require(forward[:cut].all() and reverse[cut:].all(),"Driver sequence")
    stage=np.arange(e.n)
    tail=slice(-160,None)
    bits=force(hands,'screw')
    steady=force('base',hand_links(e,"left_"))
    jaw_red=force(('near_arm','far_arm'),'faulty_module')
    jaw_green=force(('near_arm','far_arm'),'healthy_module')
    direct=force(hands,('faulty_module','healthy_module'))
    hand_load=force(hands,BODIES)
    checks={}
    def gate(name,condition):
        require(bool(condition),'Repair '+name)
        checks[name]=True
    gate("controller_completed",e.phase[-1]=='end_test' and e.n>=160)
    gate("screwdriver_extracted_and_thumb_switched",rise(driver).max()>=.075 and
         all(((switch>=.002)&(driver_force>=.25)&mask).any() and (mask & (sign*spin>=3.) & (blade>=.25)).any()
             for sign,mask in [(1,forward),(-1,reverse)]))
    gate("bimanual_left_hand_steadied_device",steady.max()>=.25)
    out=first((turn>=2.8)&(depth>=.0165)&forward,"Repair extraction")
    gate("step1_screw_unscrewed_ccw",bits.max()<.25 and blade[:out+1].max()>=.25)
    rest=first((stage>out)&(xy(cover,support)<=.045)&(force("cover","parts_tray")>0.),"Repair cover support")
    gate("step2_cover_removed_to_rest",rest<cut and rise(cover)[out:rest+1].max()>=.045)
    fault=first((stage>rest)&(jaw>=.015)&(jaw_red>=.20)&(rise(red)>=.060),"Repair red lift")
    into=first((stage>fault)&(xy(red,faulty_bin)<=.040)&(force("faulty_module","parts_tray")>0.),"Repair fault bin")
    new=first((stage>into)&(jaw>=.015)&(jaw_green>=.20)&(rise(green)>=.060),"Repair green lift")
    gate("step3_tweezers_mechanically_actuated",rise(tweezer).max()>=.045 and direct.max()<.20
         and np.all(xy(cover[rest:new],support)<=.045))
    seated=(xy(green,red[0])<=.028)&(abs(green[:,2]-red[0,2])<=.012)
    placed=first((stage>new)&seated,"Repair green seating")
    gate("step3_modules_swapped_cleanly",placed<cut and seated[tail].all() and
         (xy(red[tail],faulty_bin)<=.040).all() and (force('faulty_module','parts_tray')[tail]>0).any())
    replaced=(xy(cover,cover[0])<=.025)&(abs(cover[:,2]-cover[0,2])<=.012)
    locked=first(reverse & (depth<=.0025)&((turn.max()-turn)>=2.6)&replaced,"Repair relock")
    gate("step4_cover_reinstalled_and_screw_tightened_cw",depth[tail].mean()<=.0025 and
         turn.max()-turn[-1]>=2.6 and replaced[tail].all() and np.argmax(depth)<e.n-240 and locked>placed)
    lit=first(led==1,"Repair LED")
    press=first((stage>locked)&(button>=.003)&(index_force>=.25)&(index>=.25),"Repair index travel")
    gate("step5_index_verified_and_led_turned_green",led[0]==0 and locked<lit and (led[lit:]==1).all()
         and (button[locked:lit+1]>=.003).any() and press<e.n-160)
    gate("both_tools_returned_and_released",xy(driver[-1],driver[0])<=.04 and
         xy(tweezer[-1],tweezer[0])<=.04 and hand_load[tail].max()<.20)
    gate("no_hand_table_slam",force(hands,"Table").max()<2.5)
    return dict(checks=checks,passed=len(checks),turns_ccw=float(turn.max()),travel_mm=float(1000*depth.max()),
                final_screw_mm=float(1000*depth[tail].mean()),cw_turns=float(turn.max()-turn[-1]),
                jaw_rad=float(jaw.max()),module_lift_mm=[float(1000*rise(u).max()) for u in (red,green)],
                left_thumb_N=float(force('power_button',hand_links(e,'left_thumb_')).max()),
                right_thumb_N=float(force('power_button',hand_links(e,'right_thumb_')).max()),
                cover_error_mm=float(1000*xy(cover[-1],cover[0])),test_mm=float(1000*button.max()),
                index_N=float(index_force.max()),last_hand_N=float(hand_load[tail].max()),
                steps=dict(unscrew=out,support=rest,faulty=fault,bin=into,new=new,bay=placed,locked=locked,press=press,led=lit))
