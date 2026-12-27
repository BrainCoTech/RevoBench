"""Clear the desk, dock the electronics and press the lamp's mechanical switch."""

import numpy as np
from pxr import Gf

from .desk_tidy import DeskTidy, discard_paper
from .physics import BODY, INDEX_PADS, INDEX_POSE, STEP, show_pose


class DeskOrganization(DeskTidy):
    actions = ("Paper 1", "Paper 2", "Phone", "Headphones", "Light Off")

    targets = ("paper_ball_2", "paper_ball_1", "smartphone", "over_ear_headphones", "switch_key")

    def __init__(self, sim):
        super().__init__(sim)
        self.key = sim.view.create_rigid_body_view("/switch_key")
        self.key_cap = sim.stage.GetPrimAtPath("/World/Objects/switch_key")
        self.glow = self.objects[4].GetChild("Glow").GetAttribute("inputs:intensity")
        bulb = sim.stage.GetPrimAtPath(
            "/World/Objects/led_light_bulb/Model/Visual/_materials/Mat_BulbOpal/Principled_BSDF"
        )
        self.emission = bulb.GetAttribute("inputs:emissiveColor")
        self.finger = sim.view.create_rigid_contact_view(
            "/switch_key", [BODY + "/left_index_DIP_Link"]
        )
        self.off = False
        self.stored = {}

    def show(self):
        super().show()
        show_pose(self.key_cap, self.key.get_transforms()[0])
        if self.off:
            self.glow.Set(0.0)
            self.emission.Set(Gf.Vec3f(0))

    def run(self, sim, index):
        if index < 2:
            yield from discard_paper(
                sim,
                self.items[index],
                lambda: self.force()[index],
                [0, index * 0.013, 0],
                near_charger=index == 1,
            )
        elif index == 2:
            yield from self.phone(sim)
            self.stored[2] = self.items[2].get_transforms()[0].copy()
        elif index == 3:
            yield from self.hang(sim)
            self.stored[5] = self.items[5].get_transforms()[0].copy()
        else:
            yield from self.switch_off(sim)
        self.check(index)

    def check(self, index):
        if not all(self.in_bin(i) for i in range(min(index + 1, 2))):
            raise RuntimeError("Paper outside bin")
        # Compare to each verified, released pose, including after the light goes off.
        for step, i in ((2, 2), (3, 5)):
            if index < step:
                break
            pose = self.items[i].get_transforms()[0]
            seat = self.stored.get(i)
            if (
                seat is None
                or np.linalg.norm(pose[:3] - seat[:3]) > 0.006
                or abs(pose[3:] @ seat[3:]) < np.cos(np.deg2rad(3))
            ):
                raise RuntimeError("Device displaced")
        if index == 4 and not self.off:
            raise RuntimeError("Lamp still on")

    def switch_off(self, sim):
        rest = self.key.get_transforms()[0, :3].copy()
        q = sim.home.copy()
        q[0] = INDEX_POSE[0]
        q = sim.shift(q, [rest + [0, 0, -0.006] - INDEX_PADS[0], [0, 0, 0]])
        hover = sim.shift(q, [[0, 0, 0.10], [0, 0, 0]])
        yield from sim.move(hover, 90, "Reach")
        for label in sim.move(q, 85, "Press"):
            force = np.linalg.norm(self.finger.get_contact_force_matrix(STEP))
            if rest[2] - self.key.get_transforms()[0, 2] > 0.004 and force > 0.5:
                self.off = True
            yield label
            if self.off:
                break
        yield from sim.move(hover, 55, "Release")
        yield from sim.move(sim.home, 90, "Return")
        if not self.off or abs(self.key.get_transforms()[0, 2] - rest[2]) > 0.001:
            raise RuntimeError("Press and release the lamp switch")
