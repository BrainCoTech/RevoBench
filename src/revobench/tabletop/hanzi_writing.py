"""Fixed-start controller with read-only measurements after each PhysX step."""
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from .safety import reporting_links, require
from .verify_hanzi_writing import BODIES, KINEMATIC, RATE, SCALES, SIDES, DIGITS, TASK, PAIRS, verify, read_motion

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
    return PhysicsSchemaTools.intToSdfPath(actor).name, "_DIP_rubber_link/" in path, path.rsplit("/", 1)[-1]

class HanziWriting:
    robot = "tabletop_revotron"
    actions = ("Writing pen",)
    target = "Writing pen"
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
                    and bool(prim.GetAttribute("physics:kinematicEnabled").Get()) == (name in KINEMATIC)
                    and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                    and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                    and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                    "Missing free body or reports " + name)
            if name in KINEMATIC:
                continue
            self.masses[name] = body.get_masses().item()
            self.com[name] = body.get_coms()[0, :3].tolist()
            self.material[name] = np.unique(body.get_material_properties()[0], axis=0).tolist()
        robot.set_hand_friction(1.2, 1.0)
        self.plan = plan(robot)
        if TASK in ("hanzi_pen_writing", "open_laptop"):
            # Initial robot posture only. The USD defines all object poses.
            start = self.plan[0][1].reshape(2, 28)
            idx = np.array([0], dtype=np.int32)
            drive = np.empty((1, 56), dtype=np.float32)
            drive[0, robot.ids] = start
            robot.hand.set_dof_positions(drive, idx)
            robot.hand.set_dof_velocities(np.zeros_like(drive), idx)
            robot.hand.set_dof_position_targets(drive, idx)
            robot.target = start.copy()
        self.actors = [*self.links, "Table", *BODIES]
        self.ids = {v: i for i, v in enumerate(self.actors)}
        self.tiny_contact = None
        self.frames, self.contacts = [], []
        self.peak = np.zeros((2, 5))
        self.result = None
        self.n = 0
        size = 8 * len(self.plan)
        self.q = np.empty((size, 2, 28), 'f')
        self.objects = np.empty((size, len(BODIES), 7), 'f')
        self.hand_xyz = np.empty((size, 2, 3), "f")
        self.orient = np.empty((size, 2, 4), 'f')
        self.elbow = np.empty((size, 2), 'f')
        self.fingertips = np.empty((size, 10, 7), 'f')
        self.velocity = np.empty((size, 3), 'f')
        self.links60 = np.empty((len(self.plan), len(self.links), 7), 'f')
        self.poses = self.read()
        self.initial = self.poses.copy()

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
        self.hand_xyz[i] = xyz[self.palms, :3]
        self.orient[i] = xyz[self.palms, 3:7]
        self.fingertips[i] = xyz[self.tips]
        self.poses = self.read()
        self.objects[i] = self.poses
        self.velocity[i] = self.bodies[0].get_velocities()[0, :3]
        if i % 8 == 7:
            self.links60[i // 8] = xyz
        heads, data = r.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, pa, ca = decode(h.actor0, h.collider0)
            b, pb, cb = decode(h.actor1, h.collider1)
            require(a in self.ids and b in self.ids, f"Unbound actor {a} {b}")
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[j]
                load = abs(sum(c.impulse[u] * c.normal[u] for u in range(3))) * RATE
                depth = -1000. * c.separation
                if load < 1.e-6 and depth <= 0:
                    # Preserve the first forbidden positive impulse below the standard point filter.
                    if load > 0 and self.tiny_contact is None:
                        other = b if a == "pen" else a if b == "pen" else None
                        allowed = (pa or pb) and other in {"right_thumb_DIP_Link", "right_index_DIP_Link", "right_middle_DIP_Link"}
                        if ((other in self.robot_links and not allowed) or
                                {a, b} == {"right_middle_DIP_Link", "right_index_DIP_Link"}):
                            self.tiny_contact = dict(step=i, pair=[a, b], force_N=float(load), depth_mm=float(depth))
                    continue
                row = (i, self.ids[a], self.ids[b], int(pa or pb), load, depth,
                       *c.position, *c.normal, int({ca, cb} == {"NibCollider", "PaperCollider"}))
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
        out = dict(measured=self.q[:n], elbow_m=self.elbow[:n], hand_xyzw=self.orient[:n], hand_xyz=self.hand_xyz[:n],
                   poses=self.objects[:n], fingertip_poses=self.fingertips[:n],
                   velocity_m_s=self.velocity[:n], contacts=np.asarray(self.contacts, dtype='d').reshape(-1, 13),
                   command=np.asarray([q for _, q in self.plan]).reshape(-1, 2, 28),
                   bounds=self.robot.bounds)
        for key, value in out.items():
            if not np.isfinite(value).all():
                raise FloatingPointError("Nonfinite " + key)
        return out

    def header(self):
        return dict(first_tiny_forbidden=self.tiny_contact, task=TASK, rate_hz=RATE, steps=self.n, ticks=len(self.frames),
                    plan_ticks=len(self.plan), robot_links=self.links, actors=self.actors,
                    initial_poses=self.initial.tolist(), body_order=list(BODIES), hand_frames=[s + "_hand_base_link" for s in SIDES],
                    fingertip_links=[self.links[i] for i in self.tips], masses_kg=self.masses,
                    com_m=self.com, material_properties=self.material,
                    pose_units="world metres, xyzw", contact_fields="zero_based_step actor0 actor1 rubber force_N depth_mm x_m y_m z_m nx ny nz nib_paper",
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
