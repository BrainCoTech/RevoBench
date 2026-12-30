"""Independent replay of the 480 Hz joint, pose and PhysX contact evidence."""
from pathlib import Path
import base64
import gzip
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from .safety import require, verify_motion, verify_hand_posture

TASK = 'screwdriving'
MODELS = Path(__file__).parents[1]/'models'
RATE = 480
BODIES = ('workpiece_board', 'screw', 'screwdriver', 'screwdriver_bit', 'ratchet_guide')
SIDES = ('left','right')
DIGITS = ('thumb','index','middle','ring','little')
TARGET = 'screwdriving'
PAIRS = {TARGET:(('screwdriver', 'screwdriver_bit'), ('screwdriver', 'screwdriver_bit'))}
SEGMENTS = [('approach', 67), ('close', 21), ('verify_grip', 13), ('lift', 12), ('orient', 68), ('align_guide', 44), ('align', 24), ('engage', 40), ('wrist_prewind', 11), ('drive', 63), ('drive_hold', 1), ('wrist_return', 63), ('drive', 63), ('wrist_return', 63), ('drive', 63), ('drive_hold', 1), ('wrist_return', 63), ('drive', 63), ('wrist_return', 64), ('drive', 62), ('drive_hold', 1), ('wrist_return', 63), ('drive', 63), ('wrist_return', 63), ('drive', 62), ('drive_hold', 1), ('wrist_return', 62), ('drive', 62), ('drive_hold', 1), ('wrist_return', 62), ('drive', 62), ('drive_hold', 1), ('wrist_return', 62), ('drive', 62), ('drive_hold', 1), ('wrist_return', 62), ('drive', 62), ('wrist_return', 62), ('drive', 62), ('drive_hold', 1), ('wrist_return', 62), ('drive', 62), ('wrist_return', 62), ('drive', 62), ('drive_hold', 1), ('wrist_return', 62), ('drive', 61), ('drive_hold', 1), ('wrist_return', 62), ('drive', 61), ('drive_hold', 1), ('wrist_return', 62), ('drive', 61), ('drive_hold', 1), ('wrist_return', 61), ('drive', 62), ('drive_hold', 1), ('wrist_return', 61), ('drive', 62), ('wrist_return', 62), ('drive', 61), ('drive_hold', 1), ('wrist_return', 61), ('drive', 61), ('drive_hold', 1), ('wrist_return', 61), ('drive', 62), ('wrist_return', 62), ('drive', 56), ('shaft_stop', 22), ('withdraw', 24), ('settle', 75)]
PHASES = [phase for phase,count in SEGMENTS for _ in range(count)]
EXPECTED_LINKS = frozenset(['world', 'base_link', 'Base_L', 'Base_R', 'Link1_L', 'Link1_R', 'Link2_L', 'Link2_R', 'Link3_L', 'Link3_R', 'Link4_L', 'Link4_R', 'Link5_L', 'Link5_R', 'Link6_L', 'Link6_R', 'Link7_L', 'Link7_R', 'left_connector_link', 'right_connector_link', 'left_connector_tip', 'right_connector_tip', 'left_hand_base_link', 'right_hand_base_link', 'left_index_MPR_Link', 'left_little_MPR_Link', 'left_middle_MPR_Link', 'left_ring_MPR_Link', 'left_thumb_CMP_Link', 'right_index_MPR_Link', 'right_little_MPR_Link', 'right_middle_MPR_Link', 'right_ring_MPR_Link', 'right_thumb_CMP_Link', 'left_index_MCP_Link', 'left_little_MCP_Link', 'left_middle_MCP_Link', 'left_ring_MCP_Link', 'left_thumb_CMR_Link', 'right_index_MCP_Link', 'right_little_MCP_Link', 'right_middle_MCP_Link', 'right_ring_MCP_Link', 'right_thumb_CMR_Link', 'left_index_PIP_Link', 'left_little_PIP_Link', 'left_middle_PIP_Link', 'left_ring_PIP_Link', 'left_thumb_MCP_Link', 'right_index_PIP_Link', 'right_little_PIP_Link', 'right_middle_PIP_Link', 'right_ring_PIP_Link', 'right_thumb_MCP_Link', 'left_index_DIP_Link', 'left_little_DIP_Link', 'left_middle_DIP_Link', 'left_ring_DIP_Link', 'left_thumb_PIP_Link', 'right_index_DIP_Link', 'right_little_DIP_Link', 'right_middle_DIP_Link', 'right_ring_DIP_Link', 'right_thumb_PIP_Link', 'left_thumb_DIP_Link', 'right_thumb_DIP_Link'])
EXPECTED_BOUNDS = np.array([[[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518], [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259], [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259], [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662], [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794], [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179], [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]], [[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518], [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259], [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259], [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662], [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794], [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179], [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]]])
EXPECTED_HOME = np.array([[1.8300000429153442, -1.1200000047683716, -1.8300000429153442, -2.049999952316284, 0.0, 0.22999998927116394, 0.0, 0.3499999940395355, 0.2800000011920929, 0.10000000149011612, 0.12999999523162842, 0.08000000566244125, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296], [1.8300000429153442, -1.1200000047683716, -1.8300000429153442, -2.049999952316284, 0.0, 0.22999998927116394, 0.0, 0.3499999940395355, 0.2800000011920929, 0.10000000149011612, 0.12999999523162842, 0.08000000566244125, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296]])
LOAD_TARGETS = [2, 3]

def commands():
    from pxr import Usd
    st=Usd.Stage.Open(str(MODELS/(TASK+'_motion.usdc')))
    p=st.GetDefaultPrim()
    require(p.GetAttribute('tickHz').Get()==60,'Command frequency')
    return np.asarray(p.GetAttribute('jointTargetsRad').Get(),float).reshape(-1,2,28)

def validate_commands(q,home,bounds):
    require(q.shape==(len(PHASES),2,28) and np.isfinite(q).all(),'Bad command stream')
    require(np.all(q>=bounds[...,0]) and np.all(q<=bounds[...,1]),'Joint limit')
    require(np.allclose(q[0],home,atol=1e-6,rtol=0),'Unexpected start pose')
    peak=float(np.max(abs(np.diff(q,axis=0)))*60)
    require(peak<2.,'Joint speed')
    require(np.allclose(q[-12:],q[-1],atol=1.e-6,rtol=0),'Missing final hold')
    if TASK in ('proposal_39_handoff_dumbbell','sop_qc_packaging'):
        require(np.allclose(q[-120:],home,atol=1.e-6,rtol=0),'Return home')
    return peak

def write_trace(path,trace):
    def encode(x):
        if isinstance(x,np.ndarray):
            if x.dtype.hasobject:raise TypeError('Array of objects')
            return dict(dtype=x.dtype.str,shape=x.shape,bytes_b64=base64.b64encode(x.tobytes()).decode('ascii'))
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    with gzip.open(path,'wt',compresslevel=1) as f:
        json.dump(trace,f,default=encode,allow_nan=False,separators=(',',':'))

def read_trace(path):
    def decode(x):
        if 'bytes_b64' in x:
            typ=np.dtype(x['dtype'])
            require(typ.kind in 'fiu?b','Non-numeric trace')
            return np.frombuffer(base64.b64decode(x['bytes_b64'],validate=True),typ).reshape(x['shape'])
        return x
    with gzip.open(path,'rt') as f:return json.load(f,object_hook=decode)

def first(mask):
    idx=np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None

def intervals(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2).tolist()

def length(x):
    return np.linalg.norm(x,axis=-1)

def history(trace):
    n=len(PHASES)*8
    pairs=trace['pairs']
    c=np.asarray(trace['contacts'])
    require(c.ndim==2 and c.shape[1]==13 and len(c)>0 and np.isfinite(c).all(),'Missing contact evidence')
    step,pair=c[:,:2].astype(np.int64).T
    require(np.array_equal(c[:,:2],np.column_stack((step,pair))) and step.min()>=0 and step.max()<n
            and (np.diff(step)>=0).all() and pair.min()>=0 and pair.max()<len(pairs),'Invalid contact IDs')
    require(np.allclose(c[:,2],np.abs((c[:,4:7]*c[:,10:13]).sum(1))*RATE,atol=1e-5,rtol=1e-5),
            'Contact force and impulse differ')
    # Work in actor paths. Distinct articulated parts can share a basename.
    active=(c[:,2]>=1e-6)|(c[:,3]>0)
    peaks=np.zeros(len(pairs))
    points=np.bincount(pair[active],minlength=len(pairs))
    np.maximum.at(peaks,pair[active],c[active,3])
    lookup={s+'_'+d+'_DIP_Link':(h,j) for h,s in enumerate(SIDES) for j,d in enumerate(DIGITS)}
    by_pair={}
    loads=np.zeros((n,2,5,len(BODIES)),np.float32)
    shell=np.zeros((n,2,5),np.float32);pad=np.zeros_like(shell)
    hand=np.zeros((n,2,len(BODIES)),np.float32)
    index=np.zeros(n);seal=np.zeros(n);socket=np.zeros(n)
    order=np.argsort(pair,kind='stable')
    cuts=np.searchsorted(pair[order],np.arange(len(pairs)+1))
    self_count=table_count=0
    for row,(a,b,kind,ca,cb) in enumerate(pairs):
        require(kind==('soft' if '_DIP_rubber_link/' in ca or '_DIP_rubber_link/' in cb else 'rigid'),'Collider category')
        if points[row]:
            key=(*sorted((a,b)),kind)
            by_pair[key]=max(float(peaks[row]),by_pair.get(key,0.))
            if a in EXPECTED_LINKS and b in EXPECTED_LINKS:self_count+=int(points[row])
            if ((a in EXPECTED_LINKS and b in ('desk','Table')) or
                (b in EXPECTED_LINKS and a in ('desk','Table'))):table_count+=int(points[row])
        ix=order[cuts[row]:cuts[row+1]]
        t=step[ix]; f=c[ix,2]
        for link,obj in ((a,b),(b,a)):
            if obj not in BODIES:continue
            oi=BODIES.index(obj)
            if link in EXPECTED_LINKS and link.startswith(('left_','right_')):
                h=int(link.startswith('right_'))
                np.add.at(hand[:,h,oi],t,f)
                if obj=='sop_pkg_scanner/trigger' and link in ('right_index_MCP_Link','right_index_PIP_Link','right_index_DIP_Link'):
                    np.add.at(index,t,f)
            if link in lookup:
                h,d=lookup[link]
                np.add.at(loads[:,h,d,oi],t,f)
                if oi in LOAD_TARGETS:
                    np.add.at((pad if kind=='soft' else shell)[:,h,d],t,f)
        if {a,b}=={'screw','screwdriver_bit'}:np.add.at(socket,t,f)
        if {a,b}=={'sop_pkg_stamp/skirt','sop_pkg_manual_card'}:np.add.at(seal,t,f)
    return dict(depths=by_pair,hand=hand,dip=loads,pad=pad,shell=shell,index=index,seal=seal,
                socket=socket,self_collision_count=self_count,table_collision_count=table_count)

def verify(trace, *, diagnostic=False):
    n=len(PHASES)*8
    require(trace['task']==TASK and trace['rate_hz']==RATE and trace['tick_hz']==60
            and trace['ticks']==len(PHASES) and list(trace['body_order'])==list(BODIES)
            and trace['phase']==PHASES and np.array_equal(trace['steps'],np.arange(1,n+1)),'Trace coverage')
    names=list(trace['robot_links'])
    require(len(names)==66 and set(names)==EXPECTED_LINKS,'Incomplete robot')
    for key,shape in [('home',(2,28)),('bounds',(2,28,2)),('joints',(n,2,28)),('objects',(n,len(BODIES),7)),
                      ('links',(n,66,7)),('aux',(n,4))]:
        a=np.asarray(trace[key]);require(a.shape==shape and np.isfinite(a).all(),'Invalid '+key)
        if key in ('objects','links'):require(np.allclose(length(a[...,3:]),1,atol=1e-5),'Invalid quaternion')
    q=trace['commands'];bounds=trace['bounds']
    require(np.allclose(bounds,EXPECTED_BOUNDS,atol=1e-6,rtol=0) and np.allclose(trace['home'],EXPECTED_HOME,atol=1e-6,rtol=0),'Robot mismatch')
    require(np.array_equal(q,commands()),'Command substitution')
    speed=validate_commands(q,trace['home'],bounds)
    streams=history(trace)
    links=trace['links'];meas=trace['joints']
    elbow=float(links[:,[names.index('Link4_L'),names.index('Link4_R')],2].max())
    rigid=max([d for (a,b,k),d in streams['depths'].items() if k=='rigid']+[0.])
    overrun=max(0.,float((meas-bounds[...,1]).max()),float((bounds[...,0]-meas).max()))
    evidence=dict(ticks=len(q),substeps=n,peak_rad_s=speed,overrun=overrun,elbow_max_m=elbow,rigid_max_mm=rigid,
                  rigid_peak_pair=max(((a,b) for (a,b,kind) in streams['depths'] if kind=='rigid'),default=None,
                                      key=lambda p:streams['depths'][(*p,'rigid')]),
                  self_collision_count=streams['self_collision_count'],table_collision_count=streams['table_collision_count'])
    errors=[]
    try:evidence['verify_motion']=verify_motion(elbow,streams['depths'],EXPECTED_LINKS,worktops=('Table','desk'))
    except RuntimeError as exc:errors.append(str(exc))
    if overrun>0:errors.append('Measured joint overrun '+repr(overrun))
    palms={}
    for side in SIDES:
        quat=links[:,names.index(side+'_hand_base_link'),3:].astype(float)
        try:palms[side]=verify_hand_posture(quat,side,min_down=0.)
        except RuntimeError as exc:
            errors.append(str(exc))
            palms[side]=dict(min_down=float(-R.from_quat(quat).as_matrix()[:,2,0].max()),error=str(exc))
    evidence['posture']=palms
    gates,metrics=task_checks(trace,streams)
    errors.extend(name for name,ok in gates.items() if not ok)
    evidence.update(checks=gates,metrics=metrics,errors=errors,success=not errors)
    if not diagnostic:require(not errors,' | '.join(errors))
    return evidence

def clockwise(q):
    m=R.from_quat(q).as_matrix()
    d=m[:-1].transpose(0,2,1)@m[1:]
    return -np.degrees(np.r_[0.,np.cumsum(np.arctan2(d[:,1,0]-d[:,0,1],d[:,0,0]+d[:,1,1]))])

def task_checks(trace,streams):
    pos=trace['objects']
    phases=np.asarray(PHASES)
    angles=np.stack([clockwise(pos[:,i,3:]) for i in (2,3,1)],axis=1)
    s=pos[:,1,:3];board=pos[:,0,:3]
    rot=R.from_quat(pos[:,1,3:]).as_matrix()
    yaw=np.unwrap(np.arctan2(rot[:,1,0],rot[:,0,0]))
    turns=(yaw[0]-yaw[-1])/(2*np.pi)
    advance=(s[0,2]-s[-1,2])*1000
    radius=length(s[:,:2]-board[:,:2]).max()
    head=1000*(s[-1,2]+.021-board[-1,2]-.024)
    strokes=[]
    edge=np.r_[0,1+np.where(phases[1:]!=phases[:-1])[0],len(phases)]
    for a,b in zip(edge[:-1],edge[1:]):
        if phases[a] not in ('drive','wrist_return','drive_hold'):continue
        i,j=max(0,a*8-1),b*8-1
        h,bit,screw=angles[j]-angles[i];u=angles[i:j+1,2]
        strokes.append(dict(phase=str(phases[a]),start_480hz=i,end_480hz=j,handle_deg=h,
                            bit_deg=bit,screw_deg=screw,backdrive_deg=(np.maximum.accumulate(u)-u).max()))
    drives=[t for t in strokes if t['phase']=='drive']
    returns=[t for t in strokes if t['phase']=='wrist_return']
    require(drives and returns,'Missing strokes')
    handle=np.median([t['handle_deg'] for t in drives])
    screw=np.median([t['screw_deg'] for t in drives])
    back=max(t['backdrive_deg'] for t in returns)
    active=np.isin(phases,['drive','wrist_return','drive_hold'])
    at=np.repeat(active,8)
    palm=trace['links'][at,list(trace['robot_links']).index('right_hand_base_link'),3:]
    mat=R.from_quat(palm).as_matrix()
    d=mat[1:]@mat[:-1].transpose(0,2,1)
    span=np.degrees(np.ptp(np.r_[0.,np.cumsum(np.arctan2(d[:,1,0]-d[:,0,1],d[:,0,0]+d[:,1,1]))]))
    f=streams['dip'][7::8,1,:,2]
    grip=f[phases=='verify_grip']
    stable=len(grip)>=12 and np.minimum(grip[-12:,0],grip[-12:,1:].max(1)).min()>.15
    push=f[phases=='drive']
    opposed=np.mean((push[:,0]>2)&((push[:,1:]>1).sum(1)>=3))
    contact=np.mean(streams['socket'][7::8][phases=='drive']>.02)
    engaged=np.mean(trace['aux'][at,0]==1)
    ratio=(trace['aux'][at,3]==1).all()
    drift=angles[7::8,2][phases=='settle']
    stop=angles[7::8,2][phases=='shaft_stop']
    elapsed=len(phases)/60
    bound=np.abs(np.diff(trace['commands'],axis=0)).max((1,2)).sum()/2
    lift=np.max(pos[:,2,2]-pos[0,2,2])
    close=pos[-1,3,2]-s[-1,2]
    metrics=dict(turns=turns,advance_mm=advance,radial_mm=radius*1000,head_gap_mm=head,
                 lift_mm=lift*1000,handle_median_deg=handle,screw_median_deg=screw,strokes=strokes,
                 backdrive_max_deg=back,palm_yaw_range_deg=span,opposed_fraction=opposed,
                 drive_contact_fraction=contact,engaged_fraction=engaged,drift_turns=np.ptp(drift)/360,
                 withdrawal_mm=close*1000,duration_s=elapsed,ordered_knot_lower_bound_s_at_2=bound)
    return dict(stable_grasp=stable,lift=lift>.05,turns=4.8<=turns<=5.2,head_gap=abs(head)<.3,
                pitch=turns>0 and abs(advance/turns-3)<.2,radial=radius<.0015,
                socket_contact=contact>.8,ratio=ratio,handle=handle>=75,palm=span>=75,
                screw=screw>=70 and all(x['screw_deg']>0 and x['handle_deg']>0 for x in drives),
                backdrive=back<=5,opposed=opposed>=.9,engagement=engaged>=.98,
                duration=18<=elapsed<=40 or (40<elapsed<=55 and bound>40),
                clear=streams['socket'][-1]<.02 and close>.083,
                stopped=len(stop)>=11 and (np.abs(np.diff(stop[-11:]))*60/360<.05).all(),
                settled=len(drift)>=60 and np.ptp(drift)/360<.03),metrics


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--trace',required=True)
    args=parser.parse_args()
    print(json.dumps(verify(read_trace(args.trace)),default=lambda x:x.tolist(),allow_nan=False))
