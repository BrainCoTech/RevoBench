"""RevoSim sensor views for the native Kit panel."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from omni import ui
from PIL import Image, ImageDraw
from pxr import UsdGeom
from revosim.resources import FINGERS, SIDES, sensor_paths

from .contact import DEVICE, Contact
from .tabletop import PAIRS as TABLETOP_PAIRS
from .tabletop import TASKS as TABLETOP_TASKS

CENTER = ui.Alignment.CENTER
FIT = ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT


def publish(provider, rgba):
    provider.set_data_array(np.asarray(rgba, dtype=np.uint8), [rgba.shape[1], rgba.shape[0]])


class TactileImage:
    """Keep a CUDA buffer alive for each Kit image provider."""

    def __init__(self):
        self.provider = ui.ByteImageProvider()

    def update(self, rgba):
        self.pixels = torch.tensor(rgba, device=DEVICE, dtype=torch.uint8)
        self.provider.set_bytes_data_from_gpu(
            self.pixels.data_ptr(), [rgba.shape[1], rgba.shape[0]]
        )


def color_depth(meters):
    # RevoSim dashboard scale. The full numeric peak remains visible above 4 mm.
    u = np.clip(meters / 0.004, 0, 1)
    return np.stack(
        (255 * u, 220 * np.sqrt(u), 30 + 140 * u, np.full_like(u, 255)), axis=-1
    ).astype(np.uint8)


def marker_view(side, finger, rectangles):
    key = "pinky" if finger == "little" else finger
    with np.load(sensor_paths(side)["vtac"] / "marker_positions.npz") as d:
        valid = (
            d["distortion_valid"] & d[key + "_marker_ray_valid"] & (d[key + "_method"] == "ray_hit")
        )
        xy = d[key + "_points_camera_m"][valid, :2]
        rotation = d[key + "_camera_rotation_link"]
    corners = rectangles[key]["corners_camera_m"]
    bounds = np.asarray(corners)[:, :2]
    # Match the dashboard's common right-hand image axes and 4x motion vectors.
    if side == "left":
        xy[:, 1] *= -1
        rotation[:, 1] *= -1
    scale = [319, 239] / np.ptp(bounds, axis=0)
    points = (xy - bounds.min(0)) * scale
    base = Image.new("RGBA", (320, 240), "#101c29")
    draw = ImageDraw.Draw(base)
    for x, y in points:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#63cddc")

    def render(marker):
        image = base.copy()
        draw = ImageDraw.Draw(image)
        delta = (marker[valid] @ rotation[:, :2]) * scale * 4
        visible = np.hypot(delta[:, 0], delta[:, 1]) > 0.3
        for (x, y), (dx, dy) in zip(points[visible], delta[visible]):
            draw.line((x, y, x + dx, y + dy), fill="#ffce4a", width=3)
        return np.asarray(image)

    return render


def fingertips():
    images, peak, idle = {}, {}, set()
    pinned = None
    follow = False
    rectangles = json.loads(
        (sensor_paths("right")["vtac"] / "camera_ray_rectangles_320x240.json").read_text()
    )["rectangles"]

    def caption():
        key = pinned or ("left", "index")
        if follow and pinned is None and peak:
            key = max(peak, key=peak.get)
            if not peak[key]:
                selected.text = "No fingertip contact   /   0.000 mm"
                return
        name = " ".join(key).title()
        selected.text = f"{name}   /   {peak.get(key, 0) * 1000:.3f} mm"

    def focus(side, finger, *_):
        nonlocal pinned
        pinned = None if follow and pinned == (side, finger) else (side, finger)
        caption()

    with ui.HStack(height=18):
        ui.Label("LEFT", alignment=CENTER, name="section")
        ui.Spacer(width=62)
        ui.Label("RIGHT", alignment=CENTER, name="section")
    with ui.HStack(height=20):
        for side in SIDES:
            if side == "right":
                ui.Spacer(width=62)
            ui.Label("Marker", alignment=CENTER)
            ui.Label("Depth", alignment=CENTER)
    for finger in FINGERS:
        with ui.HStack(height=ui.Fraction(1), spacing=3):
            for side in SIDES:
                if side == "right":
                    ui.Label(finger.title(), width=62, alignment=CENTER)
                pair = TactileImage(), TactileImage()
                images[side, finger] = *pair, marker_view(side, finger, rectangles)
                for kind, image in zip(("marker", "depth"), pair):
                    ui.ImageWithProvider(
                        image.provider,
                        fill_policy=FIT,
                        identifier=f"{kind}_{side}_{finger}",
                        mouse_pressed_fn=partial(focus, side, finger),
                    )
    with ui.HStack(height=20, spacing=4):
        selected = ui.Label(
            "",
            alignment=CENTER,
            identifier="tip_caption",
            width=ui.Fraction(2),
            tooltip="Peak contact depth of the selected fingertip",
        )
        ui.Label("0", width=14, alignment=CENTER)
        ramp = ui.ByteImageProvider()
        publish(ramp, color_depth(np.tile(np.linspace(0, 0.004, 256), (12, 1))))
        ui.ImageWithProvider(ramp, fill_policy=ui.IwpFillPolicy.IWP_STRETCH)
        ui.Label("4 mm", width=42, alignment=CENTER)
    caption()

    def update(readings, *, follow_contact=False):
        nonlocal follow
        follow = follow_contact
        for side, (depths, markers, _) in readings.items():
            for finger, depth, marker in zip(FINGERS, depths, markers):
                key = side, finger
                m, d, draw = images[key]
                peak[key] = depth.max()
                if peak[key] or marker.any():
                    idle.discard(key)
                elif key in idle:
                    continue
                else:
                    idle.add(key)
                m.update(draw(marker))
                d.update(color_depth(depth))
        caption()

    return update


def pressure_panel(hands):
    pads = {s: hand.pressure for s, hand in hands.items()}
    # Orthographic open-hand view, +Y right and +Z up. Both hands use one scale.
    yz = {s: pad.centers[:, 1:] for s, pad in pads.items()}
    scale = 480 / max(np.ptp(p, axis=0).max() for p in yz.values())
    points = {s: 256 + (p - (p.max(0) + p.min(0)) / 2) * [scale, -scale] for s, p in yz.items()}
    providers = {s: TactileImage() for s in SIDES}
    values, backgrounds = {}, {}
    side_focus = "left"

    for side in SIDES:
        base = Image.new("RGBA", (512, 512), "#101c29")
        draw = ImageDraw.Draw(base)
        for x, y in points[side]:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#63cddc")
        backgrounds[side] = base

    def draw_hand(side, i):
        pad = pads[side]
        image = backgrounds[side].copy()
        draw = ImageDraw.Draw(image)
        # Paint stronger responses last where the curved sides overlap in projection.
        active = np.flatnonzero(pad.samples)
        for j in active[np.argsort(pad.samples[active])]:
            x, y = points[side][j]
            u = np.sqrt(min(1, pad.samples[j]))
            warm = min(1, 2 * u)
            color = (
                int(99 + 156 * warm),
                int(205 - 160 * max(0, 2 * u - 1)),
                int(220 - 180 * warm),
            )
            r = 3 + 3 * u
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        x, y = points[side][i]
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), outline="#fff2ad", width=3)
        providers[side].update(np.asarray(image))

    def choose(model):
        i = model.as_int
        pad = pads[side_focus]
        region = (
            pad.regions[i].replace("_", " ").title().replace("Mcp", "MCP").replace("Pip", "PIP")
        )
        channel.text = f"{region}   MT {pad.channel[i]}"
        details = []
        for side, pad in pads.items():
            draw_hand(side, i)
            ch = pad.channel[i]
            xyz = ", ".join(f"{v * 1000:.2f}" for v in pad.centers[i])
            details.append(
                f"{side.title()}   MT {ch}   {values[side][ch]:.3f}   Peak {values[side].max():.3f}\n"
                f"XYZ ({xyz}) mm"
            )
        channel.tooltip = "\n".join(details)

    def pick(side, x, y, *_):
        nonlocal side_focus
        image = images[side]
        w, h = image.computed_width, image.computed_height
        origin = [image.screen_position_x + w / 2, image.screen_position_y + h / 2]
        xy = 256 + (np.array([x, y]) - origin) * 512 / min(w, h)
        distances = np.linalg.norm(points[side] - xy, axis=1)
        i = int(distances.argmin())
        if distances[i] < 18:
            side_focus = side
            if slider.model.as_int == i:
                choose(slider.model)
            else:
                slider.model.set_value(i)

    with ui.HStack(spacing=5):
        images = {
            s: ui.ImageWithProvider(
                providers[s].provider,
                fill_policy=FIT,
                identifier="taxels_" + s,
                mouse_pressed_fn=partial(pick, s),
            )
            for s in SIDES
        }
    with ui.HStack(height=26, spacing=4):
        ui.Label("Sample", width=58, alignment=CENTER)
        slider = ui.IntSlider(min=0, max=len(points["left"]) - 1, identifier="taxel")
        channel = ui.Label("", width=144, alignment=CENTER, identifier="channel")
    slider.model.set_value(pads["left"].regions.index("palm"))
    slider.model.add_value_changed_fn(choose)

    def update(readings):
        for side, (_, _, channels) in readings.items():
            values[side] = channels
        choose(slider.model)

    return update


class Touch:
    """One explicit target per hand. Resample when a target or sensor moves."""

    def __init__(self, stage):
        self.stage = stage
        self.sensor = None
        with ui.HStack(height=26, spacing=6):
            ui.Label("Tactile Target", width=112, alignment=CENTER)
            self.menu = ui.Frame()
        self.show_tips = fingertips()
        ui.Separator(height=4)
        self.pressure_frame = ui.Frame(height=ui.Fraction(4.5))
        self.reset()

    def reset(self):
        self.targets = {
            p.GetName(): p for p in self.stage.GetPrimAtPath("/World/Objects").GetChildren()
        }
        # Bind moving parts in their own rigid frame so the surface follows each joint.
        for name, parts in {
            "bucket": {"handle": "link_0", "bucket": "base"},
            "electric_screwdriver": {
                "electric_screwdriver": "body",
                "power_button": "power_button",
                "spindle": "spindle",
            },
            "workpiece": {"screw": "screw"},
            "object_0_flat_folder": {"cover": "E_envelope_2", "folder": "E_body_1"},
            "object_0_glasses": {
                "frame": "body_8",
                "right temple": "leg1_7",
                "left temple": "leg2_6",
            },
            "micropipette": {"micropipette": "body", "plunger": "plunger_button"},
            "kettle": {"kettle": "link_0", "kettle_base": "base"},
            "pot": {"pot": "link_0", "pot_base": "base"},
            "stapler": {
                "stapler": "E_shell_1",
                "stapler_base": "E_body_2",
                "magazine": "E_stapler_needle_3",
            },
            "knob": {"knob": "link_0"},
            "power_unit": {"power_unit": "base", "power_cap": "power_cap"},
            "coffee": {"coffee": "E_body_3", "handle": "E_portafilter_4"},
            "console": {
                "console": "base",
                "vinyl": "vinyl",
                **{f"pad_{i}": f"pad_{i}" for i in range(4)},
            },
        }.items():
            if name in self.targets:
                model = self.targets[name].GetChild("Model")
                for key, part in parts.items():
                    if model.GetChild(part):
                        self.targets[key] = model.GetChild(part)
        if "keyboard" in self.targets:
            keys = self.targets["keyboard"].GetChild("Model").GetChildren()
            # The printed legends are open, non-colliding meshes above the caps.
            self.targets.update(
                (p.GetName(), p.GetChild("cap")) for p in keys if p.GetName().startswith("key_")
            )

        # Kit mounts the scene under the session layer. Stage.Open uses it as the root.
        layers = (Path(layer.realPath) for layer in self.stage.GetLayerStack())
        scene = next((p.stem for p in layers if p.match("scenes/*.usda")), None)
        task = TABLETOP_TASKS.get(scene)

        # Each pair follows the object under the left and right hands respectively.
        def resolve(name):
            if isinstance(name, tuple):
                return tuple(self.targets[key] for key in name)
            return self.targets[name]

        if task:
            left, right = TABLETOP_PAIRS[task.target]
            pairs = {task.target: (resolve(left), resolve(right))}
            self.follow_targets = {task.target}
        else:
            pairs = {}
            self.follow_targets = set()
            if scene == "open_stapler":
                # The left hand braces the bed and closes the lid. The right hand
                # opens it and picks up the loose strip, which has its own frame.
                lid = self.targets["stapler"]
                self.targets["stapler"] = (
                    (self.targets["stapler_base"], lid),
                    (lid, self.stage.GetPrimAtPath("/World/staple_strip")),
                )
            for label, left, right in (
                ("Both dice", "die_a", "die_b"),
                ("Wok + spatula", "cooking_pot", "spatula"),
                ("Both bars", "burr_x1", "burr_x0"),
                ("Frame + post", "burr_x1", "burr_z1"),
                ("Cover + pen", "cover", "object_1_insert_pen_pen"),
                ("Camera + 50mm", "dslr_body", "lens_prime"),
                ("Camera + 85mm", "dslr_body", "lens_tele"),
            ):
                if left in self.targets and right in self.targets:
                    pairs[label] = (self.targets[left], self.targets[right])
            if scene == "desk_glasses":
                # Both hands brace the frame while folding temples, and the carry
                # grip clamps the frame together with both folded temples.
                stack = (
                    self.targets["frame"],
                    self.targets["left temple"],
                    self.targets["right temple"],
                )
                self.targets["frame"] = (stack, stack)
                pairs["Both temples"] = (stack, stack)
        self.targets = {**pairs, **self.targets}
        self.build_menu(0)
        self.bound = None

    def build_menu(self, index):
        # Kit can keep the old caption when a skill changes the model off focus.
        self.menu.clear()
        with self.menu:
            self.combo = ui.ComboBox(index, *self.targets, identifier="target")

    def select(self, name):
        if isinstance(name, tuple):
            # Offer only the chords actually used, in left/right hand order.
            label = " + ".join(name)
            self.targets[label] = tuple(self.targets[key] for key in name)
            name = label
        index = list(self.targets).index(name)
        if index != self.combo.model.get_item_value_model().as_int:
            self.build_menu(index)

    def bind(self, *, reset=False):
        """Share the selected RevoSim target with a skill even when this tab is hidden."""
        if self.sensor is None:
            self.sensor = Contact(self.stage)
            with self.pressure_frame, ui.VStack(spacing=4):
                self.show_pressure = pressure_panel(self.sensor.hands)
        self.selected_target = list(self.targets)[self.combo.model.get_item_value_model().as_int]
        target = self.targets[self.selected_target]
        if reset or target != self.bound:
            self.sensor.bind(target)
            self.bound, self.last = target, {}
        return self.sensor

    def update(self):
        self.bind()
        cache = UsdGeom.XformCache()
        # Moving one hand leaves the other hand's samples and marker history intact.
        changed = []
        for side, hand in self.sensor.hands.items():
            surface = self.sensor.surfaces[side]
            links = [surface.target, *surface.pieces, *hand.pressure.links]
            matrices = [cache.GetLocalToWorldTransform(p) for p in links]
            if self.last.get(side) != matrices:
                self.last[side] = matrices
                changed.append(side)
        if changed:
            readings = self.sensor.read(cache, changed)
            self.show_tips(
                readings,
                follow_contact="beanbag" in self.targets
                or self.selected_target == "stapler"
                or self.selected_target.startswith("key_")
                or self.selected_target in self.follow_targets,
            )
            self.show_pressure(readings)
