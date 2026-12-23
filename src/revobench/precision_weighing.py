"""Dose one-gram beads onto a spring scale with two passive measuring scoops."""

import numpy as np
from pxr import Gf, Vt

DEFAULT_GRAMS = 50
MAX_GRAMS = 100
BULK = 8
TOLERANCE = 0.25
# Clockwise from the top, then the centre bar.
DIGITS = (
    "012345",
    "12",
    "01643",
    "01236",
    "5612",
    "05623",
    "056432",
    "012",
    "0123456",
    "012356",
)


def parse_grams(text):
    value = text.strip()
    if value.isdecimal() and len(value) <= 3 and 1 <= int(value) <= MAX_GRAMS:
        return int(value)
    raise ValueError(f"Enter a whole number from 1 to {MAX_GRAMS} g")


def next_scoop(goal, reading):
    """Decide only from a settled net reading, allowing for a short fill."""
    if not np.isfinite(reading) or abs(reading - round(reading)) > TOLERANCE:
        raise RuntimeError("Scale not stable")
    remaining = goal - round(reading)
    if remaining < 0:
        raise RuntimeError("Over target")
    if remaining:
        return "bulk" if remaining >= BULK else "fine"
    return None


class ScaleTask:
    """Shared passive scale, tared measurement, seven-segment display and stability gate."""

    actions = ("Execute",)
    sliders = ("pan",)

    def __init__(self, sim):
        self.balance = sim.view.create_articulation_view("/Balance")
        self.parts = {}
        for name in self.sliders:
            joint = self.balance.shared_metatype.dof_names.index(name + "_slide")
            attr = sim.stage.GetPrimAtPath("/World/Objects/" + name).GetAttribute(
                "xformOp:translate"
            )
            self.parts[name] = joint, attr, attr.Get()
        self.pan = self.parts["pan"][0]
        self.segments = [
            [
                sim.stage.GetPrimAtPath(f"/World/Display/d{i}_{j}").GetAttribute("visibility")
                for j in range(7)
            ]
            for i in range(3)
        ]
        self.indicated = 0.0
        self.display = None

    def net(self, joints):
        # 120 N/m linear load cell. Subtract the measured empty-pan deflection.
        return (self.tare - float(joints[self.pan])) * 120_000 / 9.81

    def show(self):
        joints = self.balance.get_dof_positions()[0]
        for name, (index, attr, rest) in self.parts.items():
            d = float(joints[index])
            attr.Set(rest + (Gf.Vec3d(0, 0, d) if name == "pan" else Gf.Vec3d(d, 0, 0)))
        value = round(self.indicated)
        if value != self.display:
            for segments, char in zip(self.segments, f"{value:3}"):
                lit = "" if char == " " else DIGITS[int(char)]
                for j, attr in enumerate(segments):
                    attr.Set("inherited" if str(j) in lit else "invisible")
            self.display = value

    def sample(self):
        # The display filters impact peaks at 60 Hz, independently of rendering.
        # The stability check always uses the unfiltered load cell measurements.
        g = self.net(self.balance.get_dof_positions()[0])
        self.indicated = max(0.0, self.indicated + 0.14 * (g - self.indicated))
        return g

    def progress(self, sim, motion, phase):
        for q in motion:
            self.sample()
            yield sim.step(q, f"{self.indicated:.1f} / {self.grams} g  ·  {phase}")

    def settle(self, sim, ticks):
        values = []
        for _ in range(120):
            values.append(self.sample())
            yield sim.step(sim.target, f"{self.indicated:.1f} / {self.grams} g  ·  Settling")
            if len(values) >= ticks and np.ptp(values[-ticks:]) < 0.12:
                return float(np.mean(values[-ticks:]))
        raise RuntimeError("Scale did not settle")


class PrecisionWeighing(ScaleTask):
    target = "pan"
    grams = DEFAULT_GRAMS
    sliders = ("pan", "bulk", "fine")
    parse_grams = staticmethod(parse_grams)
    hint = f"Enter 1 to {MAX_GRAMS} g, then click Execute"

    def __init__(self, sim):
        super().__init__(sim)
        self.beads = sim.view.create_rigid_body_view("/bead_*")
        # PhysX may enumerate bodies in a different order from the point instancer.
        self.order = np.argsort([int(path.split("_")[-1]) for path in self.beads.prim_paths])
        self.positions = sim.stage.GetPrimAtPath("/World/Beads").GetAttribute("positions")

    def show(self):
        super().show()
        xyz = self.beads.get_transforms()[self.order, :3]
        self.positions.Set(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(xyz)))

    def run(self, sim, index):
        def point(x, z):
            return sim.point(np.array([[-x, 0.385, z], [x, 0.385, z]]))

        hover = point(0.218, 1.038)
        ready = point(0.218, 0.971)
        inward = point(0.138, 0.971)
        yield from sim.move(hover, 96, "Taring empty pan")
        self.tare = float(self.balance.get_dof_positions()[0, self.pan])
        yield from self.progress(sim, sim.interpolate(ready, 38), "Ready")
        reading = yield from self.settle(sim, 10)
        while (scoop := next_scoop(self.grams, reading)) is not None:
            self.target = scoop
            side = 0 if scoop == "bulk" else 1
            push = ready.copy()
            push[side] = inward[side]
            label = "Coarse" if side == 0 else "Fine"
            # The finger drives only the handle. Gravity empties the pocket and
            # the spring returns it to the feed bank as the finger withdraws.
            yield from self.progress(sim, sim.interpolate(push, 29), label)
            yield from self.progress(sim, sim.interpolate(push, 6), label)
            yield from self.progress(sim, sim.interpolate(ready, 27), "Refilling")
            before = reading
            reading = yield from self.settle(sim, 12)
            if reading - before < 0.5:
                raise RuntimeError("No beads delivered")
        yield from self.progress(sim, sim.interpolate(hover, 38), "Withdrawing")
        yield from self.progress(sim, sim.interpolate(sim.home, 90), "Returning home")
        self.target = "pan"
        self.result = yield from self.settle(sim, 30)
        if abs(self.result - self.grams) > TOLERANCE:
            raise RuntimeError("Final mass off target")
        # Independent check after both hands have withdrawn. The controller
        # never uses bead positions to choose a scoop or update the scale.
        xyz = self.beads.get_transforms()[:, :3]
        inside = (np.abs(xyz[:, 0]) < 0.108) & (np.abs(xyz[:, 1] - 0.565) < 0.086)
        inside &= (xyz[:, 2] > 0.86) & (xyz[:, 2] < 0.926)
        if inside.sum() != self.grams or np.any((xyz[:, 2] < 0.95) & ~inside):
            raise RuntimeError("Check pan for spilled beads")
