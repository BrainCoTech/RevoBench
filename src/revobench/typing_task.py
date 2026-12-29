"""A pair of downward-pointing index fingers on a passive 61-switch keyboard."""

from functools import cache
from unicodedata import east_asian_width

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pxr import Gf, UsdGeom, Vt

from .motion import joint_spline
from .physics import INDEX_PADS

# The rows match key_00 through key_60 in the workstation model.
KEYS = "\x001234567890-=\0\tqwertyuiop[]\\\0asdfghjkl;'\n\0zxcvbnm,./\0\0\0\0 \0\0\0\0"
SHIFTED = KEYS.translate(
    str.maketrans(
        "abcdefghijklmnopqrstuvwxyz1234567890-=[]\\;',./",
        'ABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+{}|:"<>?',
    )
)
SHIFT_KEYS = (41, 52)
FN = 58
HOVER = np.array([0, 0, 0.018])
# Stop at the mechanical travel limit. Overdriving the spring lets the
# rigid nail reach the cap after the silicone pad has already actuated it.
PRESS = 0.004
# Displacement of the lowest rubber point from INDEX_PADS with the distal
# joint extended. The cap meets the pad diagonally, clear of the rigid nail.
PAD_OFFSET = np.array([[0.0112, 0.0196, 0.0172], [-0.0112, 0.0196, 0.0172]])


def key_pose(sim, pads):
    # Bias towards the back of the cap to clear the row nearer the wrists.
    q = sim.point(pads - PAD_OFFSET + [0, 0.0015, 0])
    q[:, 13:16] = (0.53, 0.35, -0.10)
    q[:, 16:] = (0, 0.10, 0.28, 0.19) * 3
    return q


def strokes(ch):
    if ch in KEYS and ch != "\0":
        yield KEYS.index(ch), False
    elif ch in SHIFTED and ch != "\0":
        yield SHIFTED.index(ch), True
    else:
        # The workstation accepts Unicode via Fn, hexadecimal digits and Enter.
        yield FN, False
        for digit in f"{ord(ch):x}\n":
            yield KEYS.index(digit), False


def draw(mesh, text):
    """Rasterize glyphs as horizontal strips on the workstation's existing screen mesh."""
    image = Image.new("L", (320, 128))
    line = 0
    x = 0
    glyphs = []
    for ch in text[-90:].expandtabs(4):
        width = 32 if east_asian_width(ch) in "WF" else 16
        if x + width > image.width or ch == "\n":
            x = 0
            line += 1
        if ch != "\n":
            glyphs.append((x + width // 2, line, ch))
            x += width
    pen = ImageDraw.Draw(image)
    for x, y, ch in glyphs:
        pen.text((x, 16 + (y - max(0, line - 3)) * 32), ch, 255, font=font(), anchor="mm")
    mask = np.asarray(image) > 80
    rows, edges = np.nonzero(np.diff(mask, axis=1, prepend=False, append=False))
    vertices = np.empty((2 * len(rows), 3), dtype=np.float32)
    vertices[:, 0] = np.repeat(edges * 0.002 - 0.32, 2)
    vertices[:, 1] = 0.339
    vertices[:, 2] = 0.478 - 0.002 * (np.repeat(rows, 2) + np.tile([0, 1, 1, 0], len(rows) // 2))
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(vertices))
    mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray(len(vertices) // 4, 4))
    mesh.GetFaceVertexIndicesAttr().Set(
        Vt.IntArray.FromNumpy(np.arange(len(vertices), dtype=np.int32))
    )
    mesh.GetExtentAttr().Set([(-0.32, 0.339, 0.222), (0.32, 0.339, 0.478)])


@cache
def font():
    try:
        return ImageFont.truetype("NotoSansCJK-Regular.ttc", 26, index=7)
    except OSError:
        return ImageFont.truetype("DejaVuSansMono.ttf", 26)


class Typing:
    robot = "tabletop_revotron"
    actions = ("Type",)
    target = "keyboard"

    def __init__(self, sim):
        self.keyboard = sim.view.create_articulation_view("/Keyboard")
        joints = self.keyboard.shared_metatype.dof_names
        self.ids = [joints.index(f"switch_{i:02d}") for i in range(len(KEYS))]
        model = sim.stage.GetPrimAtPath("/World/Objects/keyboard/Model")
        self.caps = [
            model.GetChild(f"key_{i:02d}").GetAttribute("xformOp:translate")
            for i in range(len(KEYS))
        ]
        self.surface = np.array([cap.Get() for cap in self.caps])
        self.keys = self.surface + model.GetParent().GetAttribute("xformOp:translate").Get()
        self.pressed = np.zeros(len(KEYS), bool)
        self.output = ""
        self.compose = None
        self.mesh = UsdGeom.Mesh(model.GetChild("base").GetChild("text"))
        self.last = None
        self.depth = np.zeros(len(KEYS))

    def show(self):
        depth = -self.keyboard.get_dof_positions()[0, self.ids]
        for i in np.flatnonzero(depth != self.depth):
            self.caps[i].Set(Gf.Vec3d(*self.surface[i]) - Gf.Vec3d(0, 0, float(depth[i])))
            self.depth[i] = depth[i]
        text = self.output + ("" if self.compose is None else "U+" + self.compose) + "_"
        if self.last != text:
            draw(self.mesh, text)
            self.last = text

    def before_step(self):
        # Sample every PhysX step with separate press and release thresholds.
        travel = -self.keyboard.get_dof_positions()[0, self.ids]
        down = (travel >= 0.002) | (self.pressed & (travel > 0.0008))
        for k in np.flatnonzero(down & ~self.pressed):
            if k in SHIFT_KEYS:
                continue
            ch = SHIFTED[k] if any(down[j] for j in SHIFT_KEYS) else KEYS[k]
            if k == FN:
                self.compose = ""
            elif self.compose is None:
                self.output += ch
            elif ch == "\n":
                self.output += chr(int(self.compose, 16))
                self.compose = None
            else:
                self.compose += ch
        self.pressed = down

    def run(self, sim, index):
        self.output = ""
        self.target = "keyboard"
        self.compose = None
        above = key_pose(sim, INDEX_PADS + [0, 0, 0.12])
        yield from sim.move(above, 92, "Approaching")
        hover = INDEX_PADS + HOVER
        yield from sim.move(key_pose(sim, hover), 44, "Ready")
        for i, ch in enumerate(self.text):
            label = f"Typing {i + 1}/{len(self.text)}"
            for k, shift in strokes(ch):
                a = int(self.keys[k, 0] >= 0.02)
                b = 1 - a
                self.target = f"key_{k:02d}"
                aim = hover.copy()
                aim[a] = self.keys[k] + HOVER
                if shift:
                    pair = [self.target, self.target]
                    pair[b] = f"key_{SHIFT_KEYS[b]:02d}"
                    self.target = tuple(pair)
                    aim[b] = self.keys[SHIFT_KEYS[b]] + HOVER
                elif aim[1, 0] - aim[0, 0] < 0.102:
                    # Move the idle hand out of the way near the keyboard centre.
                    aim[b] = INDEX_PADS[b] + HOVER + [(2 * b - 1) * 0.038, 0, 0]
                # A long joint-space traverse can dip through intervening rows.
                # Lift each moving hand over the keys, then press from a low hover.
                distance = np.linalg.norm(aim - hover, axis=1)
                ticks = int(10 + distance.max() * 212)
                arc = (aim + hover) / 2
                arc[:, 2] += 0.15 * distance
                hover = aim.copy()
                ready = key_pose(sim, hover)
                for q in joint_spline(
                    sim.target, (ticks // 2, key_pose(sim, arc)), (ticks - ticks // 2, ready)
                ):
                    yield sim.step(q, label)
                if shift:
                    aim[b, 2] = self.keys[SHIFT_KEYS[b], 2] - PRESS
                    yield from sim.move(key_pose(sim, aim), 15, label)
                aim[a, 2] = self.keys[k, 2] - PRESS
                pressed = key_pose(sim, aim)
                yield from sim.move(pressed, 15, label)
                yield from sim.move(pressed, 5, label)
                yield from sim.move(ready, 14, label)
            if self.output != self.text[: i + 1]:
                raise RuntimeError(f"Key mismatch at character {i + 1}")
        yield from sim.move(above, 62, "Lifting")
        yield from sim.move(sim.home, 92, "Returning home")
