"""Native Kit panel for browsing the bundled USD scenes."""

from functools import partial
from time import monotonic, sleep

import omni.replicator.core as rep
import omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from omni import ui
from omni.kit.viewport.utility import get_active_viewport
from pxr import Sdf, UsdGeom

from .motion import AXES, FLEX, begin_drag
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


def run(app, scenes, index, *, on_frame=None):
    initial = scenes[index]
    scenes = sorted(scenes, key=lambda p: (not has_skills(p.stem), scene_name(p.stem).lower()))
    index = scenes.index(initial)
    stage = omni.usd.get_context().get_stage()
    viewport = get_active_viewport()
    edits = Sdf.Layer.CreateAnonymous("motion")

    def load():
        # All scenes share the robot and the three calibrated cameras.
        layer = Sdf.Layer.FindOrOpen(str(scenes[index]))
        if not layer:
            raise SystemExit(f"Could not open {scenes[index].name}")
        edits.Clear()
        stage.GetSessionLayer().subLayerPaths = [edits.identifier, layer.identifier]
        view = layer.customLayerData["cameraSettings"]["Perspective"]
        viewport.camera_path = "/OmniverseKit_Persp"
        set_camera_view(view["position"], view["target"], viewport_api=viewport)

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
                new_scene = True
                refresh_previews()
            try:
                if skills.update() and preview_frames < 3 and tabs["Cameras"].checked:
                    refresh_previews()
            except (RuntimeError, ValueError) as exc:
                skills.error(exc)
            if preview_frames:
                if new_scene:
                    # Rebind RGB outputs after a layer swap, only with the cameras enabled.
                    rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
                    new_scene = False
                preview_frames -= 1
                for product, rgb, image in feeds:
                    frame = rgb.get_data()
                    if frame.size:
                        publish(image, frame)
                    if not preview_frames:
                        product.hydra_texture.set_updates_enabled(False)
            if panels["Tactile"].visible:
                touch.update()
            if on_frame is not None and not on_frame(skills, switch, selection, scenes):
                break
            # Kit's limiter only times app.update(). Include physics and sensors
            # in the same 30 Hz frame budget so a slow frame never sleeps twice.
            remaining = 1 / 30 - (monotonic() - start)
            if remaining > 0:
                sleep(remaining)
    finally:
        skills.close()
        bar.destroy()
        for _, rgb, _ in feeds:
            rgb.detach()
        for product, _, _ in feeds:
            product.destroy()
        window.destroy()
        for name in hidden:
            ui.Workspace.show_window(name, True)
