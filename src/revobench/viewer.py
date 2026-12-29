"""Native Kit panel for browsing the bundled USD scenes."""

from dataclasses import replace
from functools import partial
from time import monotonic, sleep

import numpy as np
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from omni import ui
from omni.kit.viewport.utility import get_active_viewport, get_active_viewport_window
from PIL import Image
from pxr import Sdf, Usd, UsdGeom

from .motion import AXES, FLEX, begin_drag
from .pip import (
    author_camera,
    get_pip_spec,
    has_camera,
    perspective_view,
    pip_view,
    should_show_pip,
)
from .skills import Skills, has_skills
from .tactile import FIT, Touch, publish


def motion_bar(stage, edits, refresh, touch):
    bar = ui.Window(
        "Motion",
        width=960,
        height=84,
        flags=ui.WINDOW_FLAGS_NO_CLOSE | ui.WINDOW_FLAGS_NO_SCROLLBAR,
    )
    style = {
        "Label": {"font_size": 14, "color": 0xFFFADAAD},
        "Label::title": {"font_size": 17, "color": 0xFFF8F6F2},
        "Button": {
            "font_size": 15,
            "color": 0xFFF8F6F2,
            "border_radius": 4,
            "margin": 0,
            "padding": 1,
            "background_color": 0xFF60462F,
        },
        "Button::finger": {"background_color": 0xFF4B5030},
        "Button::skill": {"background_color": 0xFF56502B},
        "Button::stop": {"background_color": 0xFF3D395E},
        "Button::reset": {"background_color": 0xFF555555},
        "Button:hovered": {"background_color": 0xFF956035},
        "Button:checked": {"background_color": 0xFFB77133},
    }
    buttons = {}
    drag = None

    def select(side):
        for name, button in hands.items():
            button.checked = name == side

    def press(key, x, y, button, *_):
        nonlocal drag
        if button == 0:
            side = "left" if hands["left"].checked else "right"
            skills.takeover(side)
            drag = (key, x, begin_drag(stage, edits, side, key), None)

    def move(x, *_args, release=False):
        nonlocal drag
        if drag is None:
            return
        key, start, apply, last = drag
        widget, caption, title = buttons[key]
        dx = x - start
        if last is None and abs(dx) < 3:
            if not release:
                return
            dx = -4 if start < widget.screen_position_x + widget.computed_width / 2 else 4
        if dx != last:
            value = dx * (0.25 if key in AXES[3:] else 0.5)
            widget.checked = True
            if apply(value):
                unit = "mm" if key in AXES[:3] else "deg"
                caption.text = f"{key}   {value:+.1f} {unit}"
                refresh()
            else:
                caption.text = f"{key}   Limit"
            drag = (key, start, apply, dx)
        if release:
            drag = None
            widget.checked = False
            caption.text = title

    def reset():
        skills.close()
        edits.Clear()
        refresh()

    def group(title, keys, width, hint):
        with ui.VStack(width=ui.Fraction(width), spacing=3):
            caption = ui.Label(title, height=17)
            with ui.HStack(spacing=4):
                for key in keys:
                    button = ui.Button(
                        f"- {key} +",
                        name="finger" if key in FLEX else "pose",
                        identifier="jog_" + key,
                        tooltip=hint,
                        mouse_pressed_fn=partial(press, key),
                        mouse_moved_fn=move,
                        mouse_released_fn=partial(move, release=True),
                    )
                    buttons[key] = button, caption, title

    def direct_control():
        ui.Label("Direct Control", name="title", height=21)
        with ui.HStack(height=52, spacing=6):
            with ui.VStack(width=62, spacing=3):
                ui.Label("HAND", height=17)
                with ui.HStack(spacing=3):
                    hands = {
                        s: ui.Button(
                            s[0].upper(),
                            identifier="hand_" + s,
                            tooltip=s.title() + " hand",
                            clicked_fn=partial(select, s),
                        )
                        for s in ("left", "right")
                    }
                    hands["right"].checked = True
            group("POSITION  (mm)", AXES[:3], 3, "World axis. Click either half for 2 mm or drag.")
            group(
                "ROTATION  (deg)",
                AXES[3:],
                3,
                "World axis. Click either half for 1 degree or drag.",
            )
            group(
                "FINGERS     - Open     + Close",
                FLEX,
                6,
                "Drag left to open or right to curl. Click for 2 degrees.",
            )
            with ui.VStack(width=50, spacing=3):
                ui.Spacer(height=17)
                ui.Button(
                    "Reset",
                    name="reset",
                    identifier="reset_pose",
                    tooltip="Stop skills and reset both hands, arms and scene objects",
                    clicked_fn=reset,
                )
        return hands

    with bar.frame, ui.VStack(style=style):
        ui.Spacer()
        with ui.HStack(height=77, spacing=10):
            with ui.VStack(width=ui.Fraction(65), spacing=4):
                hands = direct_control()
            ui.Rectangle(width=1, style={"background_color": 0xFF61605D})
            with ui.VStack(width=ui.Fraction(35), spacing=4):
                skills = Skills(stage, edits, touch, refresh)
        ui.Spacer()

    def resize(width):
        for key, (button, _, _) in buttons.items():
            button.text = (
                f"- {key} +"
                if width >= 1320
                else (f"-{key}+" if width >= 1150 or key in AXES else key)
            )

    bar.set_width_changed_fn(resize)
    return bar, skills


def scene_name(task):
    if task == "cube_reorient":
        return "Cube · Single Hand"
    spellings = {"dimm": "DIMM", "dj": "DJ", "dslr": "DSLR", "sop": "SOP"}
    return " ".join(spellings.get(word, word.title()) for word in task.split("_"))


def _create_pip_product(stage, camera):
    # Skills write poses at default USD time. Use spatial AA and extra samples
    # instead of reconstructing fine finger detail from previous poses.
    product = rep.create.render_product(camera, (768, 480), render_vars=["LdrColor"])
    settings = {
        "post:aa:op": "fxaa",
        "newDenoiser:enabled": False,
        "post:motionblur:enabled": False,
        "directLighting:sampledLighting:denoisingTechnique": "None",
        "directLighting:domeLight:denoisingTechnique": "None",
        "rt:directLighting:samples": 8,
        "rt:indirectdiffuse:enabled": False,
        "rt:reflections:enabled": False,
        # An off-camera arm can still cast a broad penumbra across the inset.
        "shadows:enabled": False,
    }
    # Replicator owns this prim in the session layer. Keep the main viewport
    # and the three camera previews on their original RTX settings.
    prim = stage.GetPrimAtPath(product.path)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for name, value in settings.items():
            attr = prim.GetAttribute("omni:rtx:" + name)
            if not attr or not attr.Set(value):
                product.destroy()
                raise RuntimeError(f"Could not set PiP render option {name}")
    return product


class PipController:
    """A second RTX feed in the active viewport. Never advance the timeline here."""

    def __init__(self, mode="manual"):
        self.mode = mode
        self.enabled = mode not in ("manual", "off")
        self.active = False
        self.view_changed = False
        self.button = self.frame = self.product = None

    def select(self, stage, layer, scene):
        self.stage, self.layer = stage, layer
        self.spec = get_pip_spec(scene)
        self.available = self.mode != "off" and has_camera(stage, self.spec)
        if self.button is not None:
            self.button.enabled = self.available

    def toggle(self):
        self.enabled = not self.enabled
        if not self.enabled:
            self.hide()

    def create(self):
        self.view = self.spec.view
        camera = author_camera(self.stage, self.layer, self.spec)
        self.product = _create_pip_product(self.stage, camera)
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach(self.product.path)
        self.image = ui.ByteImageProvider()
        self.frame = get_active_viewport_window().get_frame("revobench.pip")
        self.frame.visible = False
        with self.frame, ui.VStack():
            ui.Spacer(height=42)  # Native viewport toolbar, then 12 px.
            with ui.HStack(height=0):
                ui.Spacer()
                with ui.ZStack(width=294, height=205, visible=False) as self.inset:
                    ui.Rectangle(style={"background_color": 0xEE1A1E24})
                    with ui.VStack():
                        ui.Label(
                            "  PiP  ·  " + self.spec.label,
                            height=21,
                            style={"font_size": 14, "color": 0xFFCCDEFF},
                        )
                        ui.ImageWithProvider(self.image, fill_policy=FIT)
                    ui.Rectangle(
                        style={
                            "background_color": 0x00000000,
                            "border_width": 1,
                            "border_color": 0xFF73B5ED,
                        }
                    )
                ui.Spacer(width=12)
            ui.Spacer()

    def hide(self, *, stop_feed=None):
        if self.active:
            self.frame.visible = False
            self.inset.visible = False
            if stop_feed is None:
                stop_feed = self.mode == "manual"
            if stop_feed:
                self.product.hydra_texture.set_updates_enabled(False)
            self.active = False
            self.button.checked = False

    def update(self, skills):
        if not self.enabled or self.product is None:
            self.hide()
            return
        status = skills.status.text if skills.running else ""
        if not should_show_pip(
            self.spec,
            enabled=self.enabled,
            running=skills.running,
            status_text=status,
            mode=self.mode,
        ):
            self.hide()
            return
        view = pip_view(self.spec, status)
        self.view_changed = view != self.view
        if self.view_changed:
            # Keep the existing product and annotator bound to the same prim.
            author_camera(self.stage, self.layer, replace(self.spec, view=view))
            self.view = view
        if not self.active:
            if self.mode == "manual":
                self.product.hydra_texture.set_updates_enabled(True)
            # Let Kit lay out the empty viewport frame while RTX prepares the
            # first image. Keep the inset itself hidden until it has real pixels.
            self.frame.visible = True
            self.active = self.button.checked = True
        if self.mode in ("manual", "on"):
            self.publish()

    def publish(self):
        """Read only a rendered frame. Recordings call this after RTX catches up."""
        if not self.active:
            return False
        pixels = self.rgb.get_data()
        if pixels is None or not pixels.size:
            return False
        # Resolve this pose's 2x2 samples and keep the upload alive through
        # presentation. The viewport can otherwise reuse a cached UI raster.
        self.rgba = np.asarray(Image.fromarray(pixels).reduce(2))
        publish(self.image, self.rgba)
        self.frame.invalidate_raster()
        width, height = self.frame.computed_width, self.frame.computed_height
        if width and height:
            size = min(round(width * 0.28), 384, int((height - 75) * 1.6))
            if size < 120:
                self.inset.visible = False
                return False
            if size != self.inset.computed_width:
                self.inset.width = ui.Pixel(size)
                self.inset.height = ui.Pixel(21 + round(size * 5 / 8))
        self.inset.visible = True
        return True

    def close(self):
        self.hide(stop_feed=True)
        if self.frame is not None:
            self.frame.clear()
            self.frame = self.inset = None
        if self.product is not None:
            self.rgb.detach()
            self.product.destroy()
            self.product = self.rgb = self.image = self.rgba = None


def run(app, scenes, index, *, on_frame=None, pip_controller=None):
    initial = scenes[index]
    scenes = sorted(scenes, key=lambda p: (not has_skills(p.stem), scene_name(p.stem).lower()))
    index = scenes.index(initial)
    stage = omni.usd.get_context().get_stage()
    viewport = get_active_viewport()
    edits = Sdf.Layer.CreateAnonymous("motion")
    pip = pip_controller if pip_controller is not None else PipController()

    def load():
        # All scenes share the robot and the three calibrated cameras.
        layer = Sdf.Layer.FindOrOpen(str(scenes[index]))
        if not layer:
            raise SystemExit(f"Could not open {scenes[index].name}")
        pip.close()
        edits.Clear()
        lens = Sdf.Layer.CreateAnonymous("viewer_cameras")
        stage.GetSessionLayer().subLayerPaths = [
            lens.identifier,
            edits.identifier,
            layer.identifier,
        ]
        pip.select(stage, lens, scenes[index].stem)
        view = perspective_view(pip.spec, layer.customLayerData["cameraSettings"]["Perspective"])
        viewport.camera_path = "/OmniverseKit_Persp"
        set_camera_view(view.eye, view.target, viewport_api=viewport)
        if pip.mode != "manual" and (
            pip.spec.main_view is not None or pip.spec.main_focal_length is not None
        ):
            viewport.camera_path = author_camera(stage, lens, pip.spec, main=True)

    load()
    app.update()
    cameras = {p.GetName(): p.GetPath() for p in stage.Traverse() if p.IsA(UsdGeom.Camera)}
    feeds = []
    preview_frames = 0

    def refresh_previews():
        # While idle, stop rendering the three camera feeds.
        nonlocal preview_frames
        preview_frames = 20 if tabs["Cameras"].checked else 0
        for product, _, _ in feeds:
            product.hydra_texture.set_updates_enabled(bool(preview_frames))

    def camera(label, key, resolution, height=1):
        ui.Label(label, height=22, alignment=ui.Alignment.CENTER)
        product = rep.create.render_product(cameras[key], resolution, render_vars=["LdrColor"])
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product.path)
        image = ui.ByteImageProvider()
        ui.ImageWithProvider(image, fill_policy=FIT, height=ui.Fraction(height))
        feeds.append((product, rgb, image))

    def switch(page):
        for name, panel in panels.items():
            panel.visible = tabs[name].checked = name == page
        refresh_previews()

    def bind_cameras():
        # Kit needs one zero-time frame to bind new RGB outputs. Do it during
        # scene setup, before Skills can attach its private PhysX stage.
        if pip.available:
            pip.create()
        if preview_frames or pip.available:
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
        if pip.available and pip.mode == "manual":
            pip.product.hydra_texture.set_updates_enabled(False)

    window = ui.Window("RevoBench", width=410, height=740)
    style = {
        "Button": {"background_color": 0xFF4E443C, "border_radius": 4, "font_size": 15},
        "Button:hovered": {"background_color": 0xFF996135},
        "Button:checked": {"background_color": 0xFF925931, "color": 0xFFFFFFFF},
        "Label::section": {"color": 0xFFFED495, "font_size": 15},
    }

    names = [scene_name(p.stem) + (" (with skills)" if has_skills(p.stem) else "") for p in scenes]
    with window.frame, ui.VStack(spacing=7, style=style):
        with ui.HStack(height=26, spacing=6):
            ui.Label("  SCENE", name="section", width=68)
            menu = ui.ComboBox(index, *names, identifier="scene")
        ui.Separator(height=8)
        with ui.HStack(height=32, spacing=4):
            tabs = {
                name: ui.Button(name, identifier="tab_" + name, clicked_fn=partial(switch, name))
                for name in ("Cameras", "Tactile")
            }
            pip.button = ui.Button(
                "PiP",
                width=62,
                identifier="pip",
                enabled=pip.available,
                tooltip="Toggle the viewport close-up",
                clicked_fn=pip.toggle,
            )
            # Kit can cache the old checked color without a pointer event.
            pip.button.set_checked_changed_fn(lambda _: window.frame.invalidate_raster())
        panels = {}
        with ui.ZStack():
            with ui.VStack(spacing=5) as panels["Cameras"]:
                camera("Head camera", "cam_head", (640, 480), 3)
                with ui.HStack(height=ui.Fraction(2), spacing=6):
                    for side in ("left", "right"):
                        with ui.VStack(spacing=5):
                            camera(side.title() + " wrist", "cam_" + side, (320, 320))
            with ui.VStack(spacing=4) as panels["Tactile"]:
                touch = Touch(stage)

    bar, skills = motion_bar(stage, edits, refresh_previews, touch)
    skills.select(scenes[index].stem)
    switch("Cameras")
    new_scene = True
    selection = menu.model.get_item_value_model()
    # Kit builds the dockable editor windows over the first few frames.
    for _ in range(6):
        app.update()
    tools = {
        "Content",
        "Console",
        "Layer",
        "Stage",
        "Render Settings",
        "Property",
        "Semantics Schema Editor",
        "Simulation Settings",
        "Status Bar",
    }
    hidden = []
    try:
        for tool in ui.Workspace.get_windows():
            if tool.visible and tool.title in tools:
                hidden.append(tool.title)
                tool.visible = False
        app.update()
        main = ui.Workspace.get_window("Viewport")
        bar.dock_in(main, ui.DockPosition.BOTTOM, 0.135)
        app.update()
        main = ui.Workspace.get_window("Viewport")
        window.dock_in(main, ui.DockPosition.RIGHT, 0.35)
        app.update()
        bar.dock_tab_bar_visible = False
        while app.is_running() and window.visible:
            start = monotonic()
            app.update()
            if selection.as_int != index:
                index = selection.as_int
                skills.select(scenes[index].stem)
                load()
                touch.reset()
                refresh_previews()
                new_scene = True
            if new_scene and skills.session is None:
                bind_cameras()
                new_scene = False
            try:
                if skills.update() and preview_frames < 3 and tabs["Cameras"].checked:
                    refresh_previews()
            except (RuntimeError, ValueError) as exc:
                skills.error(exc)
            if preview_frames:
                preview_frames -= 1
                for product, rgb, image in feeds:
                    frame = rgb.get_data()
                    if frame.size:
                        publish(image, frame)
                    if not preview_frames:
                        product.hydra_texture.set_updates_enabled(False)
            if panels["Tactile"].visible:
                touch.update()
            pip.update(skills)
            if on_frame is not None and not on_frame(skills, switch, selection, scenes):
                break
            # Kit's limiter only times app.update(). Include physics and sensors
            # in the same 30 Hz frame budget so a slow frame never sleeps twice.
            remaining = 1 / 30 - (monotonic() - start)
            if remaining > 0:
                sleep(remaining)
    finally:
        pip.close()
        skills.close()
        bar.destroy()
        for _, rgb, _ in feeds:
            rgb.detach()
        for product, _, _ in feeds:
            product.destroy()
        window.destroy()
        for name in hidden:
            ui.Workspace.show_window(name, True)
