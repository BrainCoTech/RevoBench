"""Independent replay of the 480 Hz joint, pose and PhysX contact evidence."""
from pathlib import Path
import base64
import gzip
import json
import numpy as np
from scipy.spatial.transform import Rotation as R
from .safety import require, verify_motion, verify_hand_posture

TASK = 'lift_basket'
MODELS = Path(__file__).parents[1]/'models'
RATE = 480
BODIES = ('object_0_shopping_basket/E_bail_handle_01_25', 'object_0_shopping_basket/E_bail_handle_02_28', 'object_0_shopping_basket/E_body_20')
SIDES = ('left','right')
DIGITS = ('thumb','index','middle','ring','little')
TARGET = 'lift_basket'
PAIRS = {TARGET:('object_0_shopping_basket/E_bail_handle_01_25', 'object_0_shopping_basket/E_bail_handle_02_28')}
SEGMENTS = [('warmup', 40), ('approach', 254), ('insert', 79), ('engage', 60), ('lever', 106), ('open', 342), ('lift', 122), ('carry', 179), ('lower', 140), ('release', 65), ('settle_bails', 160), ('withdraw', 298)]
PHASES = [phase for phase,count in SEGMENTS for _ in range(count)]
EXPECTED_LINKS = frozenset(['world', 'base_link', 'Base_L', 'Base_R', 'Link1_L', 'Link1_R', 'Link2_L', 'Link2_R', 'Link3_L', 'Link3_R', 'Link4_L', 'Link4_R', 'Link5_L', 'Link5_R', 'Link6_L', 'Link6_R', 'Link7_L', 'Link7_R', 'left_connector_link', 'right_connector_link', 'left_connector_tip', 'right_connector_tip', 'left_hand_base_link', 'right_hand_base_link', 'left_index_MPR_Link', 'left_little_MPR_Link', 'left_middle_MPR_Link', 'left_ring_MPR_Link', 'left_thumb_CMP_Link', 'right_index_MPR_Link', 'right_little_MPR_Link', 'right_middle_MPR_Link', 'right_ring_MPR_Link', 'right_thumb_CMP_Link', 'left_index_MCP_Link', 'left_little_MCP_Link', 'left_middle_MCP_Link', 'left_ring_MCP_Link', 'left_thumb_CMR_Link', 'right_index_MCP_Link', 'right_little_MCP_Link', 'right_middle_MCP_Link', 'right_ring_MCP_Link', 'right_thumb_CMR_Link', 'left_index_PIP_Link', 'left_little_PIP_Link', 'left_middle_PIP_Link', 'left_ring_PIP_Link', 'left_thumb_MCP_Link', 'right_index_PIP_Link', 'right_little_PIP_Link', 'right_middle_PIP_Link', 'right_ring_PIP_Link', 'right_thumb_MCP_Link', 'left_index_DIP_Link', 'left_little_DIP_Link', 'left_middle_DIP_Link', 'left_ring_DIP_Link', 'left_thumb_PIP_Link', 'right_index_DIP_Link', 'right_little_DIP_Link', 'right_middle_DIP_Link', 'right_ring_DIP_Link', 'right_thumb_PIP_Link', 'left_thumb_DIP_Link', 'right_thumb_DIP_Link'])
EXPECTED_BOUNDS = np.array([[[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518], [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259], [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259], [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662], [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794], [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179], [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]], [[-3.1066997051239014, 3.1066997051239014], [-2.0943996906280518, 2.0943996906280518], [-3.1066997051239014, 3.1066997051239014], [-2.5306997299194336, 1.0471998453140259], [-3.1066997051239014, 3.1066997051239014], [-1.0471998453140259, 1.0471998453140259], [-1.5707999467849731, 1.5707999467849731], [0.0, 1.9199998378753662], [-0.42239996790885925, 1.4277000427246094], [-0.08449999243021011, 1.3291999101638794], [-0.26179996132850647, 1.553299903869629], [-0.15999998152256012, 1.7615998983383179], [-0.1745000034570694, 0.5235999226570129], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.3490999639034271, 0.43629997968673706], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.43629997968673706, 0.3490999639034271], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982], [-0.5235999226570129, 0.1745000034570694], [-0.0925000011920929, 1.5829998254776], [-0.1451999843120575, 1.6000999212265015], [-0.3219999670982361, 1.5978000164031982]]])
EXPECTED_HOME = np.array([[1.8300000429153442, -1.1200000047683716, -1.8300000429153442, -2.049999952316284, 0.0, 0.22999998927116394, 0.0, 0.3499999940395355, 0.2800000011920929, 0.10000000149011612, 0.12999999523162842, 0.08000000566244125, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296], [1.8300000429153442, -1.1200000047683716, -1.8300000429153442, -2.049999952316284, 0.0, 0.22999998927116394, 0.0, 0.3499999940395355, 0.2800000011920929, 0.10000000149011612, 0.12999999523162842, 0.08000000566244125, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296, 0.0, 0.22999998927116394, 0.2800000011920929, 0.10999999195337296]])
LOAD_TARGETS = [0, 1]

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

def task_checks(trace,streams):
    poses=trace['objects'][7::8]
    xyz=poses[:,:,:3]
    ref=R.from_quat(poses[:,2,3:]).inv()
    height=xyz[:,2,2]-xyz[0,2,2]
    high=height>=.060
    start=first(high)
    force=streams['dip'][7::8].sum(2)
    angles=[];upright=[];ratios=[]
    for j,sign in enumerate((1,-1)):
        rel=ref*R.from_quat(poses[:,j,3:])
        theta=(rel*rel[0].inv()).as_rotvec()[:,1]*sign
        angles.append(theta.max());upright.append(first(theta>=.61))
        ratios.append(float(np.mean(force[high,j,j]>.10)) if high.any() else 0.)
    both=(force[:,0,0]>.10)&(force[:,1,1]>.10)&high
    err=length(xyz[-30:,2,:2]-xyz[0,2,:2]-[.15,-.08]).max()
    rise=abs(height[-30:]).max()
    speed=length(np.diff(xyz[-31:,2],axis=0)).max()*60
    tail=streams['hand'][-240:].sum((1,2)).max()
    metrics=dict(left_right_rotation_ticks=upright,signed_peak_rad=angles,lift_tick=start,
                 lift_mm=height.max()*1000,lift_ticks=high.sum(),both_loaded_ticks=both.sum(),
                 handle_fractions=ratios,tail_xy_mm=err*1000,tail_z_mm=rise*1000,
                 tail_load_N=tail,tail_speed_m_s=speed)
    return dict(rotate_before_lift=start is not None and all(u is not None and u<start for u in upright),
                separate_handle_load=high.any() and min(ratios)>=.60 and both.any(),
                placement=err<.05 and rise<.015,released=tail<.15 and speed<.03),metrics


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--trace',required=True)
    args=parser.parse_args()
    print(json.dumps(verify(read_trace(args.trace)),default=lambda x:x.tolist(),allow_nan=False))
