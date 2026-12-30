"""Run the packaged 60 Hz targets in the public 480 Hz RevoTron simulator."""
from functools import lru_cache
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .safety import reporting_links, require
from .verify_screwdriving import (TASK, BODIES, PHASES, RATE, SIDES, DIGITS, PAIRS, TARGET,
                             MODELS, verify, commands, validate_commands)

def plan(robot):
    q = commands()
    validate_commands(q, robot.home, robot.bounds)
    return [(label, pose.ravel()) for label, pose in zip(PHASES, q, strict=True)]

@lru_cache(maxsize=1024)
def identify(actor, collider):
    from pxr import PhysicsSchemaTools
    actor = str(PhysicsSchemaTools.intToSdfPath(actor))
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    return actor.removeprefix('/revotron_bimanual/').lstrip('/'), path

class Pawl:
    """1:1 fixture pawl, transport detent and axial screw guide from the 06b runtime."""
    def __init__(self,stage,views,indices):
        self.views=views
        self.idx=indices
        self.bearing=stage.GetPrimAtPath('/tool_bearing').GetAttribute('physics:jointEnabled')
        self.spring=stage.GetPrimAtPath('/spring_holder').GetAttribute('physics:jointEnabled')
        self.thread=stage.GetPrimAtPath('/thread_guide').GetAttribute('drive:transX:physics:targetPosition')
        require(self.bearing.Get() and not self.spring.Get() and self.thread,'Missing pawl constraints')
        self.latched=True
        self.last=None
        self.slip=self.hold=self.twist=self.angle=0.
        self.zero=np.zeros((1,3),dtype='f')
        handle=views['screwdriver']
        mats=handle.get_material_properties()
        mats[...,:2]=(1.2,1.)
        handle.set_material_properties(mats,indices)

    def torque(self,name,tau):
        self.views[name].apply_forces_and_torques_at_position(
            self.zero,np.asarray(tau,dtype='f').reshape(1,3),None,self.idx,True)

    def apply(self,step):
        handle,bit,guide,screw=[self.views[n] for n in ('screwdriver','screwdriver_bit','ratchet_guide','screw')]
        h,b,g,s=[v.get_transforms()[0].astype(float) for v in (handle,bit,guide,screw)]
        rh,rb,rs=Rotation.from_quat([h[3:],b[3:],s[3:]]).as_matrix()
        axis=rb[:,2]
        wi=bit.get_velocities()[0,3:]@axis
        wh=handle.get_velocities()[0,3:]@axis
        rel=b[:3]-g[:3]
        off=b[:3]-s[:3]
        if self.latched and (step//8)%3==0 and np.linalg.norm(off[:2])<.001 and off[2]<.0247 and axis[2]>.993:
            self.latched=False
            self.bearing.Set(False)
            self.spring.Set(True)
        engaged=(not self.latched and np.linalg.norm(rel[:2])<.0035 and axis[2]>.992 and .011<rel[2]<.044)
        yaw=math.atan2(rs[1,0],rs[0,0])
        def diff(m):return math.atan2(m[1,0]-m[0,1],m[0,0]+m[1,1])
        dh=db=0.
        if self.last is not None:
            oh,ob,oy=self.last
            dh,db=diff(oh.T@rh),diff(ob.T@rb)
            self.angle+=math.remainder(yaw-oy,2*math.pi)
        self.last=rh,rb,yaw
        self.slip=min(.12,max(0.,self.slip+db-dh)) if engaged else 0.
        self.hold=min(.16,max(0.,self.hold+db)) if engaged else 0.
        self.twist=min(.06,max(-.06,self.twist+db)) if engaged else 0.
        rot=rh.T@rb
        detent=min(.045,max(-.045,-.045*math.sin(6*math.atan2(rot[1,0],rot[0,0]))-.0008*(wi-wh)))
        output=-min(.065,.55*self.slip) if engaged else detent if self.latched else 0.
        reaction=-output
        output-=min(.065,max(0.,.45*(self.hold-.006)))+.024*self.twist/.06
        self.torque('screwdriver_bit',axis*output)
        self.torque('screwdriver',axis*reaction)
        # The fixed guide supplies the net counter-torque.
        turns=-self.angle/(2*math.pi)
        self.thread.Set(float(max(-.015,min(0.,-.003*turns))))
        seat=min(1.,max(0.,(turns-4.78)/.13))
        torque=-seat*.00033*screw.get_velocities()[0,5]+min(.15,.12*max(0.,-self.angle-10*math.pi))
        self.torque('screw',[0.,0.,torque])
        return [float(engaged),reaction,output,1.]


class Screwdriving:
    robot = 'tabletop_revotron'
    target = TARGET
    actions = ('Tighten a screw with a manual ratchet',)

    def __init__(self, robot):
        from pxr import UsdUtils, UsdGeom
        from ..physics import STEP
        require(STEP == 1/RATE, 'Expected 480 Hz PhysX')
        self.robot = robot
        self.links = list(robot.meta.link_names)
        require(len(self.links) == 66 and set(self.links)==reporting_links(robot), 'Arm coverage')
        self.private = UsdUtils.StageCache.Get().Find(robot.sid)
        self.plan = plan(robot)
        self.views = {name:robot.view.create_rigid_body_view('/'+name) for name in BODIES}
        self.masses_kg = {name: view.get_masses().item() for name, view in self.views.items()}
        self.visual = {}
        for name, view in self.views.items():
            p = self.private.GetPrimAtPath('/'+name)
            prim = robot.stage.GetPrimAtPath('/World/Objects/'+name)
            require(prim and p and view.count == 1 and p.GetAttribute('physxContactReport:threshold').Get()==0, name)
            xf = UsdGeom.Xformable(prim)
            cache = UsdGeom.XformCache()
            inv = cache.GetLocalToWorldTransform(prim.GetParent()).GetInverse()
            self.visual[name] = (xf.MakeMatrixXform(), inv)
        robot.set_hand_friction(*(1.2, 1.0))
        self.indices = np.zeros(1, dtype=np.int32)
        self.drive = np.empty((1,56), np.float32)
        self.steps = 0
        self.frames = []
        self.result = None
        self.pairs = {}
        self.contacts = []
        self.n = len(self.plan)*8
        self.q = np.empty((self.n,2,28), 'f')
        self.transforms = np.empty((self.n,66,7), 'f')
        self.poses = np.empty((self.n,len(BODIES),7), 'f')
        self.aux = np.zeros((self.n,4), dtype=float)
        self.peak = np.zeros((2,5))
        self.fingers = {s+'_'+d+'_DIP_Link':(h,j) for h,s in enumerate(SIDES) for j,d in enumerate(DIGITS)}
        self.tools = []
        if TASK=='sop_qc_packaging':
            for name, joint in zip(('scanner','stamp','box'), ('trigger_joint','plunger_joint','lid_joint')):
                view=robot.view.create_articulation_view('/sop_pkg_'+name)
                require(view.count==1, name)
                self.tools.append((view,list(view.shared_metatype.dof_names).index(joint)))
            self.sealed = False
        if TASK=='screwdriving':
            self.pawl = Pawl(self.private,self.views,self.indices)

    def before_step(self):
        if self.sub:
            self.sample()
        self.sub += 1
        r=self.robot
        self.drive[0,r.ids]=self.previous+(r.target-self.previous)*(self.sub/8)
        r.hand.set_dof_position_targets(self.drive,self.indices)
        if TASK=='screwdriving':
            self.aux[self.steps]=self.pawl.apply(self.steps)

    def sample(self):
        i=self.steps
        r=self.robot
        require(r.clock==i+1, 'Missing or repeated fetch_results')
        self.q[i]=r.hand.get_dof_positions()[0,r.ids]
        self.transforms[i]=r.hand.get_link_transforms()[0]
        for row,view in zip(self.poses[i],self.views.values(),strict=True):
            row[:]=view.get_transforms()[0]
        for j,(view,axis) in enumerate(self.tools):
            self.aux[i,j]=view.get_dof_positions()[0,axis]
        if not (np.isfinite(self.poses[i]).all() and np.isfinite(self.q[i]).all()
                and np.isfinite(self.transforms[i]).all() and np.isfinite(self.aux[i]).all()):
            raise FloatingPointError(f'NaN/Inf at step {i}')
        headers,points=r.sim.get_contact_report()
        load=np.zeros((2,5))
        stamp=0.
        for head in headers:
            if not head.num_contact_data:continue
            a,ca=identify(head.actor0,head.collider0)
            b,cb=identify(head.actor1,head.collider1)
            soft='_DIP_rubber_link/' in ca or '_DIP_rubber_link/' in cb
            key=(a,b,'soft' if soft else 'rigid',ca,cb)
            for j in range(head.contact_data_offset,head.contact_data_offset+head.num_contact_data):
                point=points[j]
                force=abs(sum(point.normal[u]*point.impulse[u] for u in range(3)))*RATE
                depth=-1000.*point.separation
                if not math.isfinite(force+depth):raise FloatingPointError(f'NaN/Inf contact {i}')
                if force==0 and depth<=0:continue
                pair=self.pairs.setdefault(key,len(self.pairs))
                self.contacts.append((i,pair,force,depth,*point.normal,*point.position,*point.impulse))
                for finger,other in ((a,b),(b,a)):
                    if finger in self.fingers and other in BODIES:
                        load[self.fingers[finger]]+=force
                if {a,b}=={'sop_pkg_stamp/skirt','sop_pkg_manual_card'}:stamp+=force
        self.peak=np.maximum(self.peak,load)
        if TASK=='sop_qc_packaging':
            p=self.poses[i,:,:2]
            self.sealed |= bool(self.aux[i,1]>=.0055 and stamp>=.45 and
                                np.linalg.norm(p[1]-p[2])<.095 and np.linalg.norm(p[7]-p[1])<=.042)
            self.aux[i,3]=float(self.sealed)
        self.steps+=1

    def step(self):
        label,cmd=self.plan[len(self.frames)]
        self.previous=self.robot.target.copy()
        self.sub=0
        self.robot.step(cmd.reshape(2,28),label)
        self.sample()
        self.frames.append(label)
        return label

    def show(self):
        from pxr import Gf
        from ..physics import matrices
        if not self.steps:return
        for (op,inv),mat in zip(self.visual.values(),matrices(self.poses[self.steps-1]),strict=True):
            op.Set(Gf.Matrix4d(mat.T.tolist())*inv)
        if TASK=='sop_qc_packaging' and self.sealed:
            card=self.robot.stage.GetPrimAtPath('/World/Objects/sop_pkg_manual_card')
            for p in card.GetChildren():
                if p.GetName().startswith('qc_seal_'):
                    rgb=(.96,.98,.96) if p.GetName().endswith('bar') else (.88,.14,.18)
                    p.GetAttribute('primvars:displayColor').Set([Gf.Vec3f(*rgb)])

    def trace(self):
        require(self.steps==self.n,'Incomplete 480 Hz trace')
        return dict(task=TASK,rate_hz=RATE,tick_hz=60,ticks=len(self.frames),
                    steps=np.arange(1,self.n+1,dtype=np.int32),robot_links=self.links,
                    home=self.robot.home,bounds=self.robot.bounds,phase=self.frames,
                    commands=np.stack([q.reshape(2,28) for _,q in self.plan]),
                    joints=self.q,links=self.transforms,body_order=BODIES,objects=self.poses,
                    aux=self.aux,pairs=list(self.pairs),contacts=np.asarray(self.contacts,dtype=float).reshape(-1,13),
                    contact_fields='step0 pair normal_N depth_mm nx ny nz x_m y_m z_m ix_Ns iy_Ns iz_Ns',
                    aux_fields='engaged input_torque_Nm output_torque_Nm ratio')

    def run(self,sim,index):
        require(sim is self.robot and index==0 and not self.frames,'Reset scene before run')
        for _ in self.plan:yield self.step()
        self.result=verify(self.trace())
