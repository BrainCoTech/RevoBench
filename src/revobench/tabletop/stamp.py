"""Pick up the seal by its knob and press twice on a free hardcover notebook."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .stamp_ink import PAGE_SIZE, Ink
from .stamp_motion import plan
from .verify_stamp import BODIES, DIGITS, HZ, SUBSTEPS, body_frames, page_load, verify


@lru_cache(maxsize=1)
def paper_texture():
    # The Viewer keeps displaying the final sheet after closing the simulation.
    from omni import ui

    return ui.DynamicTextureProvider("RevoBenchStampPage")


@lru_cache(maxsize=512)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    shape = PhysicsSchemaTools.intToSdfPath(collider)
    return "desk" if name == "Table" else name, shape.name, "_DIP_rubber_link/" in str(shape)


class StampNotebook:
    robot = "tabletop_revotron"
    actions = ("Stamp notebook",)
    target = "Stamp handle"

    def __init__(self, robot):
        from pxr import UsdPhysics, UsdUtils

        from ..physics import STEP

        self.robot = robot
        self.robot_links = reporting_links(robot)
        require(
            STEP == 1 / HZ and robot.ids.size == 56 and len(self.robot_links) == 66,
            "Incomplete RevoTron or unexpected physics rate",
        )
        physics = UsdUtils.StageCache.Get().Find(robot.sid)
        for prim in physics.Traverse():
            if prim.IsA(UsdPhysics.Joint):
                for rel in ("physics:body0", "physics:body1"):
                    for path in prim.GetRelationship(rel).GetTargets():
                        require(not path.pathString.startswith("/Objects/"), "Object joint")
        self.views, self.objs = [], []
        for name in BODIES:
            path = "/Objects/" + name
            body = robot.view.create_rigid_body_view(path)
            prim = physics.GetPrimAtPath(path)
            require(
                body.count == 1
                and prim.GetAttribute("physics:rigidBodyEnabled").Get()
                and not prim.GetAttribute("physics:kinematicEnabled").Get()
                and not prim.GetAttribute("physxRigidBody:disableGravity").Get()
                and prim.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
                and "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Missing free body or contact reports for " + name,
            )
            self.views.append(body)
            self.objs.append(robot.stage.GetPrimAtPath("/World" + path))
        self.masses_kg = [body.get_masses().item() for body in self.views]
        self.materials = [
            np.unique(body.get_material_properties()[0], axis=0).tolist() for body in self.views
        ]
        self.plan = plan(robot)
        self.frames, self.contacts, self.links, self.samples = [], [], [], []
        self.result = None
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.poses = self.read()
        self.ink = Ink()

    def read(self):
        return np.stack([body.get_transforms()[0] for body in self.views])

    def show(self):
        from pxr import Gf, Sdf

        from ..physics import matrices

        # Only write to the Viewer stage. PhysX owns both object transforms.
        for prim, matrix in zip(self.objs, matrices(self.poses), strict=True):
            prim.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(matrix.T.tolist()))
        if self.ink.dirty:
            paper_texture().set_data_array(np.asarray(self.ink.page()), list(PAGE_SIZE))
            texture = self.robot.stage.GetPrimAtPath("/World/Looks/page/Color")
            texture.GetAttribute("inputs:file").Set(Sdf.AssetPath("dynamic://RevoBenchStampPage"))
            self.ink.dirty = False

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        delta = self.robot.target - self.previous
        self.drive[0, self.robot.ids] = self.previous + delta * (self.part / SUBSTEPS)
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        """One observation per fetch_results, including substep eight of each tick."""
        self.poses = self.read()
        self.samples.append(self.poses)
        self.links.append(self.robot.hand.get_link_transforms()[0].copy())
        step = self.robot.clock
        require(step == len(self.samples), "Non-consecutive PhysX samples")
        heads, data = self.robot.sim.get_contact_report()
        page_contacts = []
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ca, pad_a = decode(h.actor0, h.collider0)
            b, cb, pad_b = decode(h.actor1, h.collider1)
            kind = "soft" if pad_a or pad_b else "rigid"
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                report = (step, a, b, ca, cb, kind, force, depth, *c.position, *c.normal)
                self.contacts.append(report)
                if (a, b) in (BODIES, BODIES[::-1]):
                    page_contacts.append(report)
                if "stamp" in (a, b):
                    link = b if a == "stamp" else a
                    if link.startswith("right_") and link.split("_")[1] in DIGITS:
                        self.row.loads[1, DIGITS.index(link.split("_")[1])] += force / SUBSTEPS
        if page_contacts:
            pos, rot = body_frames(self.poses)
            load = sum(page_load(c, pos, rot) or 0 for c in page_contacts)
            self.ink.transfer((pos[0] - pos[1]) @ rot[1], rot[1].T @ rot[0], load)

    def trace(self):
        return {
            "poses": np.stack(self.samples),
            "links": np.stack(self.links),
            "names": list(self.robot.meta.link_names),
            "contacts": self.contacts,
            "masses": self.masses_kg,
            "materials": self.materials,
            "plan_ticks": len(self.plan),
            "steps": self.robot.clock,
        }

    def run(self, sim, index):
        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for label, q in self.plan:
            self.row = SimpleNamespace(label=label, loads=np.zeros((2, 5)))
            self.previous = self.robot.target.copy()
            self.part = 0
            self.robot.step(q.reshape(2, 28), label)
            self.sample()
            self.frames.append(self.row)
            self.peak = np.maximum(self.peak, self.row.loads)
            yield label
        self.result = verify(**self.trace(), live_ink=self.ink.mask)
