"""Fixed-start controller with read-only measurements after each PhysX step."""
from functools import lru_cache
from array import array
from types import SimpleNamespace
import numpy as np
from .safety import reporting_links, require
from .verify_module_repair import PHYS, FIXED, STATIC, BODIES, RATE, SCALES, SIDES, DIGITS, TASK, PAIRS, verify, read_motion

def plan(robot):
    labels, q = read_motion()
    low, high = robot.bounds.transpose(2, 0, 1)
    require(np.all((low <= q) & (q <= high)), "Joint limit")
    require(np.max(np.abs(np.diff(q, axis=0))) * 60 <= 2, "Joint speed")
    return list(zip(labels, q.reshape(len(q), 56), strict=True))

@lru_cache(maxsize=2048)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools
    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    full = str(PhysicsSchemaTools.intToSdfPath(actor))
    name = full.split("/")[-1]
    if full.lstrip("/") in PHYS:
        name = BODIES[PHYS.index(full.lstrip("/"))]
    for part in STATIC + ("Table",):
        if path.startswith("/" + part + "/"):
            name = part
    return name, "_DIP_rubber_link/" in path

class ModuleRepair:
    robot = "tabletop_revotron"
    actions = ("SOP module repair",)
    target = "SOP module repair"
    pairs = PAIRS

    def __init__(self, robot):
        from pxr import UsdUtils
        from ..physics import STEP
        require(STEP == 1 / RATE, "Physics rate")
        self.robot = robot
        self.robot_links = reporting_links(robot)
        self.links = list(robot.meta.link_names)
        self.palms = [self.links.index(s + "_hand_base_link") for s in SIDES]
        self.elbows = [self.links.index("Link4_" + s) for s in "LR"]
        self.tips = [self.links.index(s + "_" + d + "_DIP_Link") for s in SIDES for d in DIGITS]
        self.bodies = [robot.view.create_rigid_body_view("/" + name) for name in PHYS]
        self.objs = [robot.stage.GetPrimAtPath("/World/Objects/" + name) for name in BODIES]
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        self.masses, self.com, self.material = {}, {}, {}
        self.masses_kg = self.masses
        for name, body, visual in zip(BODIES, self.bodies, self.objs, strict=True):
            prim = physics.GetPrimAtPath("/" + PHYS[BODIES.index(name)])
            require(visual and body.count == 1
                    and prim.GetAttribute("physics:rigidBodyEnabled").Get()
                    and bool(prim.GetAttribute("physics:kinematicEnabled").Get()) == (name in FIXED)
                    and (name in FIXED or not prim.GetAttribute("physxRigidBody:disableGravity").Get())
                    and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                    and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                    "Missing free body or reports " + name)
            if name in FIXED:
                self.masses[name] = float(prim.GetAttribute("physics:mass").Get())
            else:
                self.masses[name] = body.get_masses().item()
            self.com[name] = body.get_coms()[0, :3].tolist()
            self.material[name] = np.unique(body.get_material_properties()[0], axis=0).tolist()
        robot.set_hand_friction(1., .9)
        self.plan = plan(robot)
        self.actors = [*self.links, "Table", *BODIES, *STATIC]
        self.ids = {v: i for i, v in enumerate(self.actors)}
        self.frames, self.contacts = [], array("d")
        self.peak = np.zeros((2, 5))
        self.result = None
        self.n = 0
        size = 8 * len(self.plan)
        self.q = np.empty((size, 2, 28), 'f')
        self.objects = np.empty((size, len(BODIES), 7), 'f')
        self.orient = np.empty((size, 2, 4), 'f')
        self.elbow = np.empty((size, 2), 'f')
        self.fingertips = np.empty((size, 10, 7), 'f')
        self.velocity = np.empty((size, 3), 'f')
        self.links60 = np.empty((len(self.plan), len(self.links), 7), 'f')
        self.poses = self.read()
        self.bind_device(robot)

    def read(self):
        return np.stack([body.get_transforms()[0] for body in self.bodies])

    def show(self):
        from pxr import Gf
        from ..physics import matrices
        for obj, matrix, scale in zip(self.objs, matrices(self.poses), SCALES, strict=True):
            matrix[:3, :3] *= scale
            obj.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

        self.lamp_display()

    def before_step(self):
        # The legacy controllers use one absolute drive command per eight fetches.
        if self.part:
            self.sample()
        self.part += 1
        self.actuate()

    def sample(self):
        i = self.n
        r = self.robot
        require(i + 1 == r.clock, "Missed fetch")
        xyz = r.hand.get_link_transforms()[0]
        self.q[i] = r.hand.get_dof_positions()[0, r.ids]
        self.elbow[i] = xyz[self.elbows, 2]
        self.orient[i] = xyz[self.palms, 3:7]
        self.fingertips[i] = xyz[self.tips]
        self.poses = self.read()
        self.objects[i] = self.poses
        self.record_device(i)
        self.velocity[i] = self.bodies[0].get_velocities()[0, :3]
        if i % 8 == 7:
            self.links60[i // 8] = xyz
        heads, data = r.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pa = decode(h.actor0, h.collider0)
            b, pb = decode(h.actor1, h.collider1)
            require(a in self.ids and b in self.ids, f"Unbound actor {a} {b}")
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[j]
                load = abs(sum(c.impulse[u] * c.normal[u] for u in range(3))) * RATE
                depth = -1000. * c.separation
                if load < 1.e-6 and depth <= 0:
                    continue
                row = (i, self.ids[a], self.ids[b], int(pa or pb), load, depth,
                       *c.position, *c.normal)
                self.contacts.extend(row)
                for link, other in ((a, b), (b, a)):
                    if link not in self.robot_links or other not in BODIES:
                        continue
                    parts = link.split("_")
                    if parts[0] in SIDES and parts[1] in DIGITS:
                        self.row.loads[SIDES.index(parts[0]), DIGITS.index(parts[1])] += load / 8
        self.n += 1

    def step(self):
        label, q = self.plan[len(self.frames)]
        self.part = 0
        self.row = SimpleNamespace(label=label, loads=np.zeros((2, 5)))
        self.robot.step(q.reshape(2, 28), label)
        self.sample()
        self.frames.append(self.row)
        self.peak = np.maximum(self.peak, self.row.loads)
        return self.row

    def arrays(self):
        n = self.n
        out = dict(measured=self.q[:n], elbow_m=self.elbow[:n], hand_xyzw=self.orient[:n],
                   poses=self.objects[:n], fingertip_poses=self.fingertips[:n],
                   velocity_m_s=self.velocity[:n], contacts=np.frombuffer(self.contacts, dtype='d').reshape(-1, 12),
                   command=np.asarray([q for _, q in self.plan]).reshape(-1, 2, 28),
                   bounds=self.robot.bounds)
        out["device"] = self.aux[:n]
        for key, value in out.items():
            if not np.isfinite(value).all():
                raise FloatingPointError("Nonfinite " + key)
        return out

    def header(self):
        return dict(task=TASK, rate_hz=RATE, steps=self.n, ticks=len(self.frames),
                    plan_ticks=len(self.plan), robot_links=self.links, actors=self.actors,
                    body_order=list(BODIES), hand_frames=[s + "_hand_base_link" for s in SIDES],
                    fingertip_links=[self.links[i] for i in self.tips], masses_kg=self.masses,
                    com_m=self.com, material_properties=self.material,
                    pose_units="world metres, xyzw", contact_fields="zero_based_step actor0 actor1 rubber force_N depth_mm x_m y_m z_m nx ny nz",
                    phase=[row.label for row in self.frames])

    def trace(self):
        return {**self.header(), **{k: v.tolist() for k, v in self.arrays().items()}}

    def verify(self):
        return verify({**self.header(), **self.arrays()})

    def run(self, sim, index):
        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for _ in self.plan:
            yield self.step().label
        self.result = self.verify()

    def bind_device(self, robot):
        self.driver = robot.view.create_articulation_view('/electric_screwdriver/body')
        self.unit = robot.view.create_articulation_view('/device/base')
        self.jaws = robot.view.create_articulation_view('/tweezers/bridge')
        self.di = {s:i for i,s in enumerate(self.unit.shared_metatype.dof_names)}
        self.ti = {s:i for i,s in enumerate(self.driver.shared_metatype.dof_names)}
        self.ji = {s:i for i,s in enumerate(self.jaws.shared_metatype.dof_names)}
        self.direction, self.angle, self.prev = 1, 0., None
        self.motor = self.lamp = False
        self.zero = np.array([0], np.int32)
        self.aux = np.empty((8*len(self.plan), 10), 'd')
        self.index_view = robot.view.create_rigid_contact_view(['/device/test_button'],
            [['/revotron_bimanual/right_index_'+s+'_Link' for s in ('MCP','PIP','DIP')]])

    def thread(self, device):
        spin = float(device[self.di["screw_spin"]])
        if self.prev is not None:
            self.angle += (spin-self.prev+np.pi)%(2*np.pi)-np.pi
        self.prev=spin

    def actuate(self):
        # Same 6 mm thread lead, switch hysteresis and spindle drive as z07_50.
        if self.row.label == 'rise_over_rack':
            self.direction = -1
        d = self.unit.get_dof_positions()[0]
        t = self.driver.get_dof_positions()[0]
        self.thread(d)
        depth, button = d[self.di['screw_depth']], -t[self.ti['button_joint']]
        if (self.direction == 1 and depth >= .0195) or (self.direction == -1 and depth <= .0005):
            self.motor = False
        elif button >= .002:
            self.motor = True
        elif button < .001:
            self.motor = False
        v = np.zeros_like(t)
        v[self.ti['spindle_joint']] = 14 * self.direction * int(self.motor)
        z = np.zeros_like(d)
        z[self.di['screw_depth']] = np.clip(.006*self.angle/(2*np.pi),0,.020)
        self.driver.set_dof_velocity_targets(v[None],self.zero)
        self.unit.set_dof_position_targets(z[None],self.zero)

    def record_device(self, i):
        d = self.unit.get_dof_positions()[0]
        self.thread(d)
        t = self.driver.get_dof_positions()[0]
        speed = self.driver.get_dof_velocities()[0, self.ti['spindle_joint']]
        j = self.jaws.get_dof_positions()[0]
        index = float(np.linalg.norm(self.index_view.get_contact_force_matrix(1/RATE),axis=-1).sum())
        travel = -d[self.di['test_button_joint']]
        depth = d[self.di['screw_depth']]
        if self.direction < 0 and travel >= .003 and index >= .20 and depth <= .003:
            cover, faulty, good = self.poses[[4,5,7],:3]
            bay = [.02,.515]
            self.lamp |= (np.linalg.norm(good[:2]-bay)<=.028 and abs(good[2]-.8385)<=.014
                          and np.linalg.norm(faulty[:2]-bay)>=.080 and np.linalg.norm(cover[:2]-bay)<=.028
                          and abs(cover[2]-.8785)<=.014)
        self.aux[i] = [self.angle/(2*np.pi),depth,-t[self.ti['button_joint']],speed,
                       j[self.ji['near_jaw_joint']],j[self.ji['far_jaw_joint']],travel,index,
                       int(self.lamp),self.direction]

    def lamp_display(self):
        p = self.robot.stage.GetPrimAtPath('/World/Objects/base/VerificationLamp')
        p.GetAttribute('primvars:displayColor').Set([(.04,1.,.04) if self.lamp else (1.,.02,.01)])
