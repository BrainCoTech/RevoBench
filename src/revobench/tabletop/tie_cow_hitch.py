"""A bimanual cow hitch. Only joint targets are replayed by the controller."""

from array import array
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from .safety import reporting_links, require
from .verify_tie_cow_hitch import (
    BODIES,
    DIGITS,
    HZ,
    LABELS,
    MODELS,
    SIDES,
    SUBSTEPS,
    TASK,
    N,
    verify,
)


def plan(robot):
    """Read one absolute, double-precision 56-joint command per 60 Hz tick."""
    from pxr import Usd

    stage = Usd.Stage.Open(str(MODELS / f"{TASK}_motion.usdc"))
    motion = stage.GetDefaultPrim()
    q = np.asarray(motion.GetAttribute("jointTargetsRad").Get()).reshape(-1, 2, 28)
    low, high = robot.bounds.transpose(2, 0, 1)
    require(motion.GetAttribute("tickHz").Get() == 60, "Wrong command frequency")
    # The tensor drive and its reported limits use float32. Check the exact
    # drive values, retaining doubles only for the substep interpolation.
    applied = q.astype(np.float32)
    require(
        len(q) == LABELS[-1][0] and np.all((low <= applied) & (applied <= high)), "Invalid plan"
    )
    require(np.allclose(q[0], robot.home, atol=1.0e-6), "Unexpected initial pose")
    require(np.allclose(q[-120:], robot.home, atol=1.0e-6), "Missing return home")
    require(np.max(np.abs(np.diff(q, axis=0))) * 60 < 2, "Joint target too fast")
    return [
        (next(label for stop, label in LABELS if i < stop), target) for i, target in enumerate(q)
    ]


@lru_cache(maxsize=1024)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    path = str(PhysicsSchemaTools.intToSdfPath(collider))
    if path.startswith("/Bar/"):
        return "bar", False
    if path.startswith("/Table/"):
        return "desk", False
    return PhysicsSchemaTools.intToSdfPath(actor).name, "_DIP_rubber_link/" in path


def check_capsule(mesh, length, radius):
    """The tessellation includes the equator and both poles of the collision surface."""
    from pxr import UsdGeom

    require(
        mesh
        and mesh.GetTypeName() == "Mesh"
        and not UsdGeom.Xformable(mesh).GetOrderedXformOps()
        and mesh.GetAttribute("subdivisionScheme").Get() == "none",
        "Missing or transformed capsule mesh",
    )
    points = np.asarray(mesh.GetAttribute("points").Get(), dtype=float)
    half_span = length / 2 + radius
    require(
        points.ndim == 2
        and points.shape[1] == 3
        and len(points) > 0
        and np.allclose(points.min(0), [-half_span, -radius, -radius], atol=1e-8)
        and np.allclose(points.max(0), [half_span, radius, radius], atol=1e-8),
        "Wrong capsule dimensions",
    )
    offset = points.copy()
    offset[:, 0] -= np.clip(points[:, 0], -length / 2, length / 2)
    require(
        np.allclose(np.linalg.norm(offset, axis=1), radius, rtol=0, atol=1e-8),
        "Visual surface differs from the collision capsule",
    )


def check_stage(stage):
    """Reject missing pivots, non-dynamic links or a disabled collision surface."""
    from pxr import Usd, UsdGeom

    from .tie_cow_hitch_geometry import (
        AXES,
        BAR_HALF,
        BAR_RADIUS,
        CENTRE,
        PITCH,
        RADIUS,
    )

    scene = stage.GetPrimAtPath("/Physics")
    require(
        scene.GetAttribute("physxScene:timeStepsPerSecond").Get() == HZ
        and scene.GetAttribute("physxScene:solverType").Get() == "TGS"
        and not scene.GetAttribute("physxScene:enableGPUDynamics").Get()
        and scene.GetAttribute("physxScene:enableEnhancedDeterminism").Get()
        and np.isclose(scene.GetAttribute("physics:gravityMagnitude").Get(), 9.81)
        and np.allclose(scene.GetAttribute("physics:gravityDirection").Get(), [0, 0, -1]),
        "Expected CPU TGS",
    )
    bar = stage.GetPrimAtPath("/Bar")
    rod = bar.GetChild("rod")
    wood = stage.GetPrimAtPath("/Wood")
    transform = np.asarray(UsdGeom.Xformable(bar).ComputeLocalToWorldTransform(0)).T
    require(
        np.allclose(transform[:3, :3], AXES, atol=1.0e-7)
        and np.allclose(transform[:3, 3], CENTRE)
        and rod.GetTypeName() == "Capsule"
        and not bar.GetAttribute("physics:rigidBodyEnabled").Get()
        and not bar.GetRelationship("physics:filteredPairs").GetTargets()
        and np.isclose(rod.GetAttribute("height").Get(), 2 * BAR_HALF)
        and np.isclose(rod.GetAttribute("radius").Get(), BAR_RADIUS)
        and np.isclose(wood.GetAttribute("physics:staticFriction").Get(), 0.42)
        and np.isclose(wood.GetAttribute("physics:dynamicFriction").Get(), 0.3444)
        and bar.GetAttribute("physxContactReport:threshold").Get() == 0
        and stage.GetPrimAtPath("/Table").GetAttribute("physxContactReport:threshold").Get() == 0,
        "Incorrect bar geometry, material or reporting",
    )
    require(
        len(stage.GetPrimAtPath("/Pivots").GetChildren()) == N - 1
        and len(stage.GetPrimAtPath("/Objects").GetChildren()) == N,
        "Incorrect rope size",
    )
    # The stand is a fixed triangle mesh assembly. Check every surface against
    # the display layer, down to the screws and the turned brass collars.
    visual = Usd.Stage.Open(str(MODELS / f"{TASK}.usdc"))
    # The attached scene has already completed its first gravity step when
    # the controller is constructed. Compare the two authored rest poses.
    initial = Usd.Stage.Open(str(MODELS / f"{TASK}_physics.usdc"))
    stand = visual.GetPrimAtPath("/World/Stand")
    check_capsule(stand.GetChild("Rail"), 2 * BAR_HALF, BAR_RADIUS)
    require(
        len(bar.GetChildren()) == len(stand.GetChildren()) == 77
        and np.allclose(
            np.asarray(UsdGeom.Xformable(stand).ComputeLocalToWorldTransform(0)).T, transform
        ),
        "Missing stand members or stand transform mismatch",
    )
    for part in bar.GetChildren():
        if part == rod:
            continue
        shown = stand.GetChild(part.GetName())
        require(
            shown
            and shown.GetTypeName() == part.GetTypeName() == "Mesh"
            and "PhysicsCollisionAPI" in part.GetMetadata("apiSchemas").GetAppliedItems()
            and part.GetAttribute("physics:collisionEnabled").Get()
            and part.GetAttribute("physics:approximation").Get() == "none"
            and np.isclose(part.GetAttribute("physxCollision:contactOffset").Get(), 0.00025)
            and part.GetAttribute("physxCollision:restOffset").Get() == 0
            and not UsdGeom.Xformable(part).GetOrderedXformOps()
            and not UsdGeom.Xformable(shown).GetOrderedXformOps()
            and all(
                np.array_equal(part.GetAttribute(k).Get(), shown.GetAttribute(k).Get())
                for k in ("points", "faceVertexCounts", "faceVertexIndices")
            ),
            "Inactive or mismatched stand surface " + part.GetName(),
        )
    shapes = [rod]
    for i, name in enumerate(BODIES):
        p = stage.GetPrimAtPath("/Objects/" + name)
        shown = visual.GetPrimAtPath("/World/Objects/" + name)
        check_capsule(shown.GetChild("Braid"), PITCH, RADIUS)
        require(
            len(shown.GetChildren()) == 1
            and np.allclose(
                UsdGeom.Xformable(shown).ComputeLocalToWorldTransform(0),
                UsdGeom.Xformable(initial.GetPrimAtPath(p.GetPath())).ComputeLocalToWorldTransform(
                    0
                ),
                atol=1e-7,
            ),
            "Incorrect displayed initial fold",
        )
        require(
            p
            and p.GetAttribute("physics:rigidBodyEnabled").Get()
            and not p.GetAttribute("physics:kinematicEnabled").Get()
            and not p.GetAttribute("physxRigidBody:disableGravity").Get()
            and p.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0
            and np.isclose(p.GetAttribute("physxRigidBody:angularDamping").Get(), 2.0)
            and np.isclose(p.GetAttribute("physxRigidBody:linearDamping").Get(), 0.5)
            and np.isclose(p.GetAttribute("physics:mass").Get(), 0.065 * PITCH)
            and len(p.GetChildren()) == 3
            and p.GetAttribute("physxRigidBody:solverPositionIterationCount").Get() == 40
            and p.GetAttribute("physxRigidBody:solverVelocityIterationCount").Get() == 6
            and not p.GetRelationship("physics:filteredPairs").GetTargets()
            and p.GetMetadata("apiSchemas")
            and "PhysxContactReportAPI" in p.GetMetadata("apiSchemas").GetAppliedItems()
            and p.GetAttribute("physxContactReport:threshold").Get() == 0,
            "Inactive or unreported rope segment " + name,
        )
        # Three co-linear sub-shapes share a single mass and contact envelope.
        for j in range(3):
            shape = p.GetChild(f"strand_{j}")
            require(
                shape
                and shape.GetTypeName() == "Capsule"
                and np.isclose(shape.GetAttribute("height").Get(), PITCH / 3)
                and np.isclose(shape.GetAttribute("radius").Get(), RADIUS)
                and np.allclose(
                    shape.GetAttribute("xformOp:translate").Get(), [(j - 1) * PITCH / 3, 0, 0]
                ),
                "Incorrect capsule partition",
            )
            shapes.append(shape)
        if i == 0:
            continue
        joint = stage.GetPrimAtPath(f"/Pivots/pivot_{i - 1:02d}")
        require(
            joint
            and joint.GetTypeName() == "PhysicsJoint"
            and joint.GetAttribute("physics:jointEnabled").Get() is not False
            and not joint.GetAttribute("physics:collisionEnabled").Get(),
            "Missing inter-segment pivot",
        )
        for k in range(2):
            targets = joint.GetRelationship(f"physics:body{k}").GetTargets()
            require(
                [str(t) for t in targets] == ["/Objects/" + BODIES[i - 1 + k]]
                and np.allclose(
                    joint.GetAttribute(f"physics:localPos{k}").Get(), [(0.5 - k) * PITCH, 0, 0]
                ),
                "Incorrect rope adjacency",
            )
        for axis in "XYZ":
            require(
                joint.GetAttribute(f"limit:trans{axis}:physics:low").Get() == 1
                and joint.GetAttribute(f"limit:trans{axis}:physics:high").Get() == -1
                and joint.GetAttribute(f"limit:rot{axis}:physics:low").Get() == -78
                and joint.GetAttribute(f"limit:rot{axis}:physics:high").Get() == 78
                and np.isclose(
                    joint.GetAttribute(f"drive:rot{axis}:physics:stiffness").Get(),
                    np.radians(0.00015),
                    atol=1e-12,
                )
                and np.isclose(
                    joint.GetAttribute(f"drive:rot{axis}:physics:damping").Get(),
                    np.radians(0.000020),
                    atol=1e-12,
                )
                and joint.GetAttribute(f"drive:rot{axis}:physics:type").Get() == "force"
                and joint.GetAttribute(f"drive:rot{axis}:physics:targetPosition").Get() == 0
                and joint.GetAttribute(f"drive:rot{axis}:physics:targetVelocity").Get() == 0,
                "Non-passive rope joint",
            )
    for shape in shapes:
        require(
            shape
            and shape.GetAttribute("physics:collisionEnabled").Get()
            and shape.GetAttribute("axis").Get() == "X"
            and [str(p) for p in shape.GetRelationship("material:binding:physics").GetTargets()]
            == ["/Wood" if shape == rod else "/Textile"]
            and np.isclose(shape.GetAttribute("physxCollision:contactOffset").Get(), 0.00025)
            and shape.GetAttribute("physxCollision:restOffset").Get() == 0.0,
            "Missing or changed rope/bar collision",
        )


class TieCowHitch:
    robot = "tabletop_revotron"
    actions = ("Tie cow hitch",)
    target = "Braided rope"
    strands = BODIES

    def __init__(self, robot):
        from pxr import UsdUtils

        from ..physics import STEP

        self.robot = robot
        links = reporting_links(robot)
        require(
            STEP == 1 / HZ and len(links) == 66 and len(robot.meta.dof_names) == 56,
            "Expected the full RevoTron and 480 Hz solver",
        )
        check_stage(UsdUtils.StageCache.Get().Find(robot.sid))
        self.order = (*BODIES, *robot.meta.link_names, "bar", "desk")
        self.ids = {key: i for i, key in enumerate(self.order)}
        self.digits = {
            self.ids[f"{side}_{digit}_DIP_Link"]: (i, j)
            for i, side in enumerate(SIDES)
            for j, digit in enumerate(DIGITS)
        }
        self.views = []
        self.masses_kg = {}
        self.materials = []
        self.objs = []
        for key in BODIES:
            v = robot.view.create_rigid_body_view("/Objects/" + key)
            require(v.count == 1, "Missing rope body " + key)
            self.views.append(v)
            self.masses_kg[key] = v.get_masses().item()
            self.materials.append(v.get_material_properties()[0])
            node = robot.stage.GetPrimAtPath("/World/Objects/" + key)
            self.objs.append(node.GetAttribute("xformOp:transform"))
        robot.set_hand_friction(1.30, 1.15)
        self.hand_materials = np.unique(robot.hand.get_material_properties().reshape(-1, 3), axis=0)
        self.plan = plan(robot)
        self.frames = []
        self.result = None
        self.peak = np.zeros((2, 5))
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.array([0], np.int32)
        count = SUBSTEPS * len(self.plan)
        self.steps = np.zeros(count, np.int32)
        self.joints = np.empty((count, 2, 28), np.float32)
        self.links = np.empty((count, 66, 7), np.float32)
        self.rope = np.empty((count, N, 7), np.float32)
        self.contacts = array("d")

    def show(self):
        from pxr import Gf

        from ..physics import matrices

        if self.robot.clock:
            measured = matrices(self.rope[self.robot.clock - 1])
            for attr, m in zip(self.objs, measured, strict=True):
                attr.Set(Gf.Matrix4d(m.T.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        self.drive[0, self.robot.ids] = self.previous + self.delta * self.part
        self.robot.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        """Fetch after every solver step. Aggregate by body pair within that step only."""
        robot = self.robot
        step = robot.clock
        k = step - 1
        self.steps[k] = step
        self.joints[k] = robot.hand.get_dof_positions()[0, robot.ids]
        self.links[k] = robot.hand.get_link_transforms()[0]
        for row, v in zip(self.rope[k], self.views, strict=True):
            row[:] = v.get_transforms()[0]
        heads, data = robot.sim.get_contact_report()
        pairs = {}
        for h in heads:
            if not h.num_contact_data:
                continue
            first, fa = decode(h.actor0, h.collider0)
            second, fb = decode(h.actor1, h.collider1)
            a, b = self.ids[first], self.ids[second]
            sign = 1
            if a > b:
                a, b = b, a
                sign = -1
            soft = fa or fb
            key = a, b, soft
            for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[j]
                v, n = c.impulse, c.normal
                force = abs(v[0] * n[0] + v[1] * n[1] + v[2] * n[2]) * HZ
                depth = -1000 * c.separation
                if force == 0 and depth <= 0:
                    continue
                if key not in pairs:
                    pairs[key] = [0.0, 0.0, 0.0, 0.0, 0.0]
                val = pairs[key]
                val[0] = max(val[0], depth)
                val[1] += force
                val[2] += sign * v[0] * HZ
                val[3] += sign * v[1] * HZ
                val[4] += sign * v[2] * HZ
        for (a, b, soft), vals in pairs.items():
            self.contacts.extend((step, a, b, soft, *vals))
            if a < N and soft and b in self.digits:
                self.row.loads[self.digits[b]] += vals[1] / SUBSTEPS

    def step(self):
        label, target = self.plan[len(self.frames)]
        self.row = SimpleNamespace(label=label, loads=np.zeros_like(self.peak))
        self.part = 0
        self.previous = self.robot.target.copy()
        self.delta = (target - self.previous) / SUBSTEPS
        self.robot.step(target, label)
        self.sample()
        self.frames.append(self.row)
        self.peak = np.maximum(self.peak, self.row.loads)
        return self.row

    def trace(self):
        return {
            "task": TASK,
            "rate_hz": HZ,
            "steps": self.steps,
            "ticks": len(self.frames),
            "targets_rad": np.array([q for _, q in self.plan]),
            "joints_rad": self.joints,
            "home_rad": self.robot.home,
            "order": self.order,
            "names": self.order[N:-2],
            "masses_kg": list(self.masses_kg.values()),
            "materials": self.materials,
            "hand_materials": self.hand_materials,
            "link_poses": self.links,
            "rope_poses": self.rope,
            "contact_fields": "step a b soft max_depth_mm normal_N ax_N ay_N az_N",
            "contacts": np.frombuffer(self.contacts, dtype=np.float64).reshape(-1, 9),
        }

    def run(self, sim, index):
        require(sim is self.robot and index == 0 and not self.frames, "Reset the scene first")
        for _ in self.plan:
            yield self.step().label
        self.result = verify(self.trace())
