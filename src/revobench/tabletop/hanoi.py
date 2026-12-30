"""Fixed-start solve hanoi skill. The only commands are absolute RevoTron joint targets."""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from .safety import require, reporting_links
from .verify_hanoi import BODIES, VISIBLE, SCALES, TASK, TICKS, RATE, SIDES, commands, limits, verify

PHASES = ((30, 'settle'), (146, '1_small_rise'), (201, '1_small_open_high'), (391, '1_small_approach'),
 (521, '1_small_descend'), (575, '1_small_grip'), (731, '1_small_lift'), (921, '1_small_carry'),
 (959, '1_small_align'), (1119, '1_small_seat'), (1174, '1_small_open'),
 (1307, '1_small_withdraw'), (1339, '1_small_settle'), (1519, '2_medium_approach'),
 (1649, '2_medium_descend'), (1703, '2_medium_grip'), (1859, '2_medium_lift'),
 (2049, '2_medium_carry'), (2087, '2_medium_align'), (2247, '2_medium_seat'),
 (2302, '2_medium_open'), (2435, '2_medium_withdraw'), (2467, '2_medium_settle'),
 (2647, '3_small_approach'), (2777, '3_small_descend'), (2831, '3_small_grip'),
 (2987, '3_small_lift'), (3177, '3_small_carry'), (3215, '3_small_align'),
 (3375, '3_small_seat'), (3430, '3_small_open'), (3563, '3_small_withdraw'),
 (3595, '3_small_settle'), (3775, '4_large_approach'), (3905, '4_large_descend'),
 (3959, '4_large_grip'), (4115, '4_large_lift'), (4305, '4_large_carry'),
 (4343, '4_large_align'), (4503, '4_large_seat'), (4558, '4_large_open'),
 (4691, '4_large_withdraw'), (4723, '4_large_settle'), (4903, '5_small_approach'),
 (5033, '5_small_descend'), (5087, '5_small_grip'), (5243, '5_small_lift'),
 (5433, '5_small_carry'), (5471, '5_small_align'), (5631, '5_small_seat'),
 (5686, '5_small_open'), (5819, '5_small_withdraw'), (5851, '5_small_settle'),
 (6031, '6_medium_approach'), (6161, '6_medium_descend'), (6215, '6_medium_grip'),
 (6371, '6_medium_lift'), (6561, '6_medium_carry'), (6599, '6_medium_align'),
 (6759, '6_medium_seat'), (6814, '6_medium_open'), (6947, '6_medium_withdraw'),
 (6979, '6_medium_settle'), (7034, '7_small_open_high'), (7224, '7_small_approach'),
 (7354, '7_small_descend'), (7408, '7_small_grip'), (7564, '7_small_lift'),
 (7754, '7_small_carry'), (7792, '7_small_align'), (7952, '7_small_seat'),
 (8007, '7_small_open'), (8140, '7_small_withdraw'), (8172, '7_small_settle'), (8357, 'home'),
 (8417, 'free'))
PAIRS_SPEC = (('large', 'medium', 'small'), ('large', 'medium', 'small'))


def plan(robot):
    q = commands()
    limits(q, robot.bounds, commanded=True)
    start = 0
    result = []
    for end,label in PHASES:
        result.extend((label, row.ravel()) for row in q[start:end])
        start = end
    require(len(result)==TICKS, "Stage count mismatch")
    return result


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools
    n = PhysicsSchemaTools.intToSdfPath(actor).name
    p = str(PhysicsSchemaTools.intToSdfPath(collider))
    return ("desk" if n == "Table" else n), "_DIP_rubber_link/" in p, p


class SolveHanoi:
    robot = "tabletop_revotron"
    actions = ('Solve Hanoi',)
    target = 'Hanoi rings'

    def __init__(self, robot):
        from pxr import UsdUtils
        from ..physics import STEP
        require(STEP == 1 / RATE, "Unexpected step")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        robot.set_hand_friction(1.2, 1.0)
        self.plan = plan(robot)
        self.palms = [robot.meta.link_names.index(s+"_hand_base_link") for s in SIDES]
        self.elbows = [robot.meta.link_names.index("Link4_"+s) for s in "LR"]
        self.bodies = []
        self.objs = []
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        for n, shown in zip(BODIES,VISIBLE,strict=True):
            path = "/Objects/"+n
            body = robot.view.create_rigid_body_view(path)
            p = physics.GetPrimAtPath(path)
            require(body.count==1 and p.GetAttribute("physics:rigidBodyEnabled").Get()
                    and bool(p.GetAttribute("physics:kinematicEnabled").Get()) == (n=="base")
                    and (n=="base" or not p.GetAttribute("physxRigidBody:disableGravity").Get())
                    and "PhysxContactReportAPI" in p.GetAppliedSchemas()
                    and p.GetAttribute("physxContactReport:threshold").Get()==0.,
                    "Invalid body/report "+n)
            self.bodies.append(body)
            self.objs.append(robot.stage.GetPrimAtPath("/World/Objects/"+shown))

        self.start = robot.clock
        self.masses_kg = {
            name: body.get_masses().item() for name, body in zip(BODIES, self.bodies, strict=True)
        }
        self.frames = []
        self.peak = np.zeros((2, 5))
        self.ticks = self.steps = self.part = 0
        self.result = None
        self.observer = None
        self.samples = {key: np.empty((TICKS*8,*dims),dtype=np.float32) for key,dims in
                        {"poses_m_xyzw":(len(BODIES),7), "measured_rad":(2,28),
                         "elbow_m":(2,), "hand_xyzw":(2,4)}.items()}
        self.contacts = []
        self.poses = self.read()

    def read(self):
        return np.stack([body.get_transforms()[0] for body in self.bodies])

    def show(self):
        from pxr import Gf
        from ..physics import matrices
        for obj, mat, scale in zip(self.objs, matrices(self.poses), SCALES, strict=True):
            local = mat.T.copy()
            local[:3,:3] *= scale
            obj.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(local.tolist()))

    def before_step(self):
        # Manipulation.step holds each archived 60 Hz target for exactly eight substeps.
        if self.part:
            self.sample()
        self.part += 1

    def sample(self):
        i = self.steps
        robot = self.robot
        require(robot.clock-self.start == i+1, "Skipped physics step")
        self.poses = self.read()
        links = robot.hand.get_link_transforms()[0]
        self.samples["poses_m_xyzw"][i] = self.poses
        self.samples["measured_rad"][i] = robot.hand.get_dof_positions()[0,robot.ids]
        self.samples["elbow_m"][i] = links[self.elbows,2]
        self.samples["hand_xyzw"][i] = links[self.palms,3:7]
        require(all(np.isfinite(x[i]).all() for x in self.samples.values()),f"NaN/Inf at {i+1}")
        require(self.samples["elbow_m"][i].max() <= 1.27, f"Elbow at {i+1}: {self.samples['elbow_m'][i]}")
        q = self.samples["measured_rad"][i]
        delta = max(float((robot.bounds[...,0]-q).max()),float((q-robot.bounds[...,1]).max()))
        require(delta <= 0, f"Joint overrun at {i+1}: {delta} rad")
        heads, points = robot.sim.get_contact_report()
        contacts = []
        for h in heads:
            if not h.num_contact_data:
                continue
            a,pa,path_a = decode(h.actor0,h.collider0)
            b,pb,path_b = decode(h.actor1,h.collider1)
            kind = "soft" if pa or pb else "rigid"
            for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                c = points[k]
                f = float(sum(c.impulse[j]*c.normal[j] for j in range(3))*RATE)
                d = float(-1000*c.separation)
                require(np.isfinite([f,d]).all(),f"Nonfinite contact at {i+1}")
                if abs(f)<1.e-6 and d<=0.:
                    continue
                row = (a,b,kind,f,d,*map(float,c.position),*map(float,c.normal))
                require(kind!="rigid" or d<=.5,f"Rigid penetration at {i+1}: {row}")
                require(not (a in self.robot_links and b in self.robot_links),f"Self contact at {i+1}: {row}")
                require(not ((a=="desk" and b in self.robot_links) or
                             (b=="desk" and a in self.robot_links)),f"Table contact at {i+1}: {row}")
                contacts.append(row)
                if self.observer is not None and self.part==8:
                    self.observer(self.ticks,row,path_a,path_b,links)
        self.contacts.append(contacts)
        self.steps += 1

    def step(self):
        label, q = self.plan[self.ticks]
        self.part = 0
        self.robot.step(q.reshape(2,28),label)
        self.sample()
        self.ticks += 1
        # Average the eight substep loads for the viewer's 60 Hz frame.
        digits = ("thumb", "index", "middle", "ring", "little")
        loads = np.zeros((2, 5))
        for reports in self.contacts[-8:]:
            for a, b, _, force, *_ in reports:
                for link, other in ((a, b), (b, a)):
                    if link in self.robot_links and other in BODIES:
                        side, digit, *_ = link.split("_") + [""]
                        if side in SIDES and digit in digits:
                            loads[SIDES.index(side), digits.index(digit)] += abs(force) / 8
        frame = SimpleNamespace(label=label, loads=loads)
        self.frames.append(frame)
        self.peak = np.maximum(self.peak, loads)
        return frame

    def trace(self):
        return dict(task=TASK,rate_hz=RATE,ticks=self.ticks,steps=self.steps,
                    step=np.arange(1,self.steps+1),body_order=BODIES,
                    robot_links=sorted(self.robot_links),bounds_rad=self.robot.bounds,
                    command_rad=commands(),contacts=self.contacts,
                    contact_fields="actor0 actor1 kind N depth_mm x_m y_m z_m nx ny nz",
                    **{k:v[:self.steps] for k,v in self.samples.items()})

    def verify(self):
        return verify(self.trace())

    def run(self, sim, index):
        require(sim is self.robot and index==0 and not self.ticks, "Reset the scene first")
        for _ in self.plan:
            yield self.step().label
        self.result = self.verify()
