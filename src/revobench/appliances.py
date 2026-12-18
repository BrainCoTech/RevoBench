"""Contact-driven skills for the lid sliders and stapler hinge."""

import numpy as np
from pxr import Gf
from scipy.spatial.transform import Rotation


class Pinch:
    """Approach with the right hand and keep the passive joint under finger control."""

    fingers = ("thumb", "index")

    def __init__(self, sim):
        path = "/" + self.target
        self.unit = sim.view.create_articulation_view(path + "/root_joint")
        self.model = sim.stage.GetPrimAtPath("/World/Objects" + path + "/Model")
        self.tips = sim.view.create_rigid_contact_view(
            [f"/revotron_bimanual/right_{finger}_DIP_Link" for finger in self.fingers],
            [[path + "/" + self.link]] * len(self.fingers),
        )
        self.open = sim.home.copy()
        self.open[1] = [*self.arm, *self.spread, *([0, 1.3, 1.3, 0.9] * (5 - len(self.fingers)))]
        self.hover = sim.shift(self.open, np.array([[0, 0, 0], [0, 0, 0.08]]))

    def force(self):
        return np.linalg.norm(self.tips.get_contact_force_matrix(1 / 480), axis=-1).ravel()

    def run(self, sim, index):
        if index == 0:
            yield from sim.move(self.hover, 135, "Approaching")
            yield from sim.move(self.open, 72, "Lowering hand")
            grasp = self.open.copy()
            grasp[1, 7 : 7 + len(self.pinch)] = self.pinch
            for q in sim.interpolate(grasp, 60):
                yield sim.step(q, "Grasping")
                if self.force().min() >= self.min_force:
                    break
            else:
                raise RuntimeError("Grip missed")
            yield from self.follow(sim, True)
            if not self.opened() or self.force().sum() <= 0.2:
                raise RuntimeError("Grip slipped")
        else:
            yield from self.follow(sim, False)
            yield from sim.move(self.open, 48, "Releasing")
            yield from sim.move(self.hover, 64, "Withdrawing")
            yield from sim.move(sim.home, 135, "Returning home")
            for _ in range(60):
                yield sim.step(sim.home, "Checking release")
                if not self.closed() or self.force().sum() >= 0.1:
                    raise RuntimeError("Incomplete release")


class Kettle(Pinch):
    actions = ("Lift Lid", "Lower Lid")
    target = "kettle"
    link = "link_0"
    min_force = 0.45
    offset = 0.003
    # Right arm, then thumb and index joint targets in radians.
    arm = (0.15061, -1.383629, -0.017821, -0.642368, 0.807809, -0.949988, 0.175706)
    spread = (
        1.485349,
        1.4127,
        0.231167,
        0.162833,
        0.573494,
        -0.145062,
        0.604701,
        0.877318,
        0.026223,
    )
    pinch = (1.475197, 1.4127, 0.392792, 0.274741, 0.410749, -0.1595, 0.843142, 0.906652, -0.195366)

    def __init__(self, sim):
        super().__init__(sim)
        self.open = sim.shift(self.open, np.array([[0, 0, 0], [0, 0, self.offset]]))
        self.travel = float(self.unit.get_dof_limits()[0, 0, 1])
        self.translation = self.model.GetChild(self.link).GetAttribute("xformOp:translate")

    def height(self):
        return float(self.unit.get_dof_positions()[0, 0])

    def opened(self):
        return self.height() >= self.travel * 0.75

    def closed(self):
        return abs(self.height()) <= self.travel * 0.15

    def follow(self, sim, opening):
        distance = (self.travel * 0.88 if opening else 0) - self.height()
        goal = sim.shift(sim.target, np.array([[0, 0, 0], [0, 0, distance]]))
        yield from sim.move(goal, 72, "Lifting lid" if opening else "Lowering lid")

    def show(self):
        # The visual model is scaled by 0.2. Its translation is in model space.
        self.translation.Set(Gf.Vec3d(0, 0, self.height() / 0.2))


class Pot(Kettle):
    target = "pot"
    fingers = ("thumb", "index", "middle")
    min_force = 1.95
    offset = 0.0
    arm = (0.43509, -1.51775, -0.42105, -0.12283, 1.19933, -1.03168, 0.82328)
    spread = (
        0,
        0.98374,
        1.325,
        0.45,
        0.86,
        0.19215,
        0.13275,
        0.84872,
        1.09347,
        0.23992,
        0.17555,
        0.83249,
        1.0949,
    )
    pinch = (
        0,
        0.98374,
        1.21,
        0.165,
        0.61,
        0.19215,
        0.13275,
        1.20372,
        1.09347,
        0.23992,
        0.17555,
        1.18749,
        1.0949,
    )


class Stapler(Pinch):
    actions = ("Open", "Close")
    target = "stapler"
    link = "E_shell_1"
    min_force = 3.5
    arm = (1.102221, -1.568301, -1.069807, -1.354664, 1.367239, 0.436099, -0.601561)
    spread = (
        1.439546,
        1.389583,
        0.341745,
        0.552879,
        -0.145,
        -0.159273,
        0.75019,
        0.493707,
        0.144483,
    )
    pinch = (
        1.454191,
        1.4127,
        0.898234,
        -0.001874,
        -0.143015,
        -0.1595,
        0.963542,
        0.663198,
        -0.253277,
    )

    def __init__(self, sim):
        super().__init__(sim)
        meta = self.unit.shared_metatype
        self.hinge = meta.dof_names.index("RevoluteJoint_stapler_1_up")
        self.links = {
            meta.link_names.index(name): self.model.GetChild(name).GetAttribute("xformOp:transform")
            for name in (self.link, "E_stapler_needle_3")
        }

    def angle(self):
        return -float(self.unit.get_dof_positions()[0, self.hinge])

    def opened(self):
        return self.angle() >= np.pi / 4

    def closed(self):
        return abs(self.angle()) <= np.radians(8)

    def follow(self, sim, opening):
        # Keep the wrist on the hinge arc, at most five degrees ahead of the cover.
        radius = np.array([0.176016, -0.100088, 0.167696])
        previous = 0 if opening else self.arc
        for _ in range(42):
            angle = self.angle()
            if opening and angle >= 0.83 or not opening and angle <= 0.015:
                break
            goal = min(angle + 0.085, 0.95) if opening else max(angle - 0.085, 0)
            turn = Rotation.from_euler("y", [-previous, -goal]).apply(radius)
            delta = np.array([np.zeros(3), turn[1] - turn[0]])
            rot = np.array([[0, 0, 0], [0, previous - goal, 0]])
            command = sim.shift(sim.target, delta, rot)
            yield from sim.move(command, 7, "Opening cover" if opening else "Closing cover")
            previous = goal
        self.arc = previous

    def show(self):
        poses = self.unit.get_link_transforms()[0]
        base = poses[self.unit.shared_metatype.link_names.index("E_body_2"), :3]
        for index, attr in self.links.items():
            p = poses[index]
            m = Gf.Matrix4d(1)
            m.SetRotate(Gf.Quatd(float(p[6]), *p[3:6].tolist()))
            m.SetTranslateOnly(Gf.Vec3d(*(p[:3] - base).tolist()))
            attr.Set(m)
