"""Fixed-start rotate and return cap skill. The only commands are absolute RevoTron joint targets."""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from .safety import require, reporting_links
from .verify_tube_cap import BODIES, VISIBLE, SCALES, TASK, TICKS, RATE, SIDES, commands, limits, verify

PHASES = ((60, 'settle'), (205, 'side'), (290, 'reach'), (356, 'steady'), (526, 'approach'),
 (608, 'descend'), (656, 'grasp'), (1676, 'turn'), (1700, 'pause'), (1838, 'move_brace'),
 (1862, 'pause'), (1908, 'relax'), (2029, 'reposition'), (2079, 'repinch'), (3099, 'turn'),
 (3123, 'pause'), (3261, 'move_brace'), (3285, 'pause'), (3331, 'relax'), (3452, 'reposition'),
 (3502, 'repinch'), (4522, 'turn'), (4546, 'pause'), (4684, 'move_brace'), (4708, 'pause'),
 (4754, 'relax'), (4875, 'reposition'), (4925, 'repinch'), (5945, 'turn'), (5969, 'pause'),
 (6107, 'move_brace'), (6131, 'pause'), (6177, 'relax'), (6298, 'reposition'),
 (6348, 'repinch'), (7368, 'turn'), (7392, 'pause'), (7530, 'move_brace'), (7554, 'pause'),
 (7600, 'relax'), (7721, 'reposition'), (7771, 'repinch'), (8791, 'turn'), (8815, 'pause'),
 (8861, 'relax'), (8982, 'reposition'), (9032, 'repinch'), (10052, 'turn'), (10076, 'pause'),
 (10122, 'relax'), (10243, 'reposition'), (10293, 'repinch'), (11313, 'turn'), (11337, 'pause'),
 (11383, 'relax'), (11504, 'reposition'), (11554, 'repinch'), (12158, 'turn'), (12182, 'pause'),
 (12227, 'confirm'), (12273, 'relax'), (12337, 'reposition'), (12387, 'repinch'),
 (13407, 'turn'), (13431, 'pause'), (13569, 'move_brace'), (13593, 'pause'), (13639, 'relax'),
 (13760, 'reposition'), (13810, 'repinch'), (14830, 'turn'), (14854, 'pause'),
 (14992, 'move_brace'), (15016, 'pause'), (15062, 'relax'), (15183, 'reposition'),
 (15233, 'repinch'), (16253, 'turn'), (16277, 'pause'), (16415, 'move_brace'), (16439, 'pause'),
 (16485, 'relax'), (16606, 'reposition'), (16656, 'repinch'), (17676, 'turn'), (17700, 'pause'),
 (17838, 'move_brace'), (17862, 'pause'), (17908, 'relax'), (18029, 'reposition'),
 (18079, 'repinch'), (19099, 'turn'), (19123, 'pause'), (19261, 'move_brace'), (19285, 'pause'),
 (19331, 'relax'), (19452, 'reposition'), (19502, 'repinch'), (20522, 'turn'), (20546, 'pause'),
 (20684, 'move_brace'), (20708, 'pause'), (20754, 'relax'), (20875, 'reposition'),
 (20925, 'repinch'), (21602, 'turn'), (21626, 'pause'), (21671, 'confirm'), (21707, 'rest'))
PAIRS_SPEC = ('body_link', ('body_link', 'cap_link'))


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


class RotateTubeCap:
    robot = "tabletop_revotron"
    actions = ('Rotate and return cap',)
    target = 'Tube and cap'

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
