"""Fixed-start controller with read-only measurements after each PhysX step."""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from .safety import reporting_links, require
from .verify_pliers_nut import BODIES, RATE, JOINTS, ART_PATH, SCALES, SIDES, DIGITS, TASK, PAIRS, verify, read_motion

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
    actor_path = str(PhysicsSchemaTools.intToSdfPath(actor))
    name = actor_path.removeprefix("/Objects/") if actor_path.startswith("/Objects/") else actor_path.rsplit("/",1)[-1]
    return name, "_DIP_rubber_link/" in path

class PliersNut:
    robot = "tabletop_revotron"
    actions = ("Pliers and nut",)
    target = "Pliers and nut"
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
        self.bodies = [robot.view.create_rigid_body_view("/Objects/" + name) for name in BODIES]
        self.objs = [robot.stage.GetPrimAtPath("/World/Objects/" + name) for name in BODIES]
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        self.masses, self.com, self.material = {}, {}, {}
        self.masses_kg = self.masses
        for name, body, visual in zip(BODIES, self.bodies, self.objs, strict=True):
            prim = physics.GetPrimAtPath("/Objects/" + name)
            require(visual and body.count == 1
                    and prim.GetAttribute("physics:rigidBodyEnabled").Get()
                    and not prim.GetAttribute("physics:kinematicEnabled").Get()
                    and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                    and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                    and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                    "Missing free body or reports " + name)
            self.masses[name] = body.get_masses().item()
            self.com[name] = body.get_coms()[0, :3].tolist()
            self.material[name] = np.unique(body.get_material_properties()[0], axis=0).tolist()
        robot.set_hand_friction(1.0, .9)
        self.plan = plan(robot)
        self.actors = [*self.links, "Table", *BODIES]
        self.ids = {v: i for i, v in enumerate(self.actors)}
        self.frames, self.contacts = [], []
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
        self.art = robot.view.create_articulation_view(ART_PATH)
        require(self.art.count == 1 and self.art.max_dofs == len(JOINTS), "Articulation binding")
        self.order = [self.art.shared_metatype.dof_names.index(j) for j in JOINTS]
        self.initial = self.art.get_dof_positions()[0, self.order].tolist()
        self.hinge = np.empty((size,len(JOINTS)), "f")
        self.dh = np.empty_like(self.hinge)
        self.vel = np.empty((size,len(BODIES),6), "f")

    def read(self):
        return np.stack([body.get_transforms()[0] for body in self.bodies])

    def show(self):
        from pxr import Gf
        from ..physics import matrices
        for obj, matrix, scale in zip(self.objs, matrices(self.poses), SCALES, strict=True):
            matrix[:3, :3] *= scale
            obj.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))

    def before_step(self):
        # The legacy controllers use one absolute drive command per eight fetches.
        if self.part:
            self.sample()
        self.part += 1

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
        self.hinge[i] = self.art.get_dof_positions()[0, self.order]
        self.dh[i] = self.art.get_dof_velocities()[0, self.order]
        self.vel[i] = np.stack([b.get_velocities()[0] for b in self.bodies])
        self.velocity[i] = self.vel[i,0,:3]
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
                self.contacts.append(row)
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
        out = dict(hinge_rad=self.hinge[:n], hinge_velocity=self.dh[:n], object_velocity=self.vel[:n], measured=self.q[:n], elbow_m=self.elbow[:n], hand_xyzw=self.orient[:n],
                   poses=self.objects[:n], fingertip_poses=self.fingertips[:n],
                   velocity_m_s=self.velocity[:n], contacts=np.asarray(self.contacts, dtype='d').reshape(-1, 12),
                   command=np.asarray([q for _, q in self.plan]).reshape(-1, 2, 28),
                   bounds=self.robot.bounds)
        for key, value in out.items():
            if not np.isfinite(value).all():
                raise FloatingPointError("Nonfinite " + key)
        return out

    def header(self):
        return dict(joints=JOINTS, initial_hinge_rad=self.initial, task=TASK, rate_hz=RATE, steps=self.n, ticks=len(self.frames),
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
