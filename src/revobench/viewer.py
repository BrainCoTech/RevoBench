"""Native Kit panel for browsing the bundled USD scenes."""

from functools import partial
from time import monotonic, sleep

import carb.settings
import omni.replicator.core as rep
import omni.usd
from isaacsim.core.utils.viewports import set_camera_view
from omni import ui
from omni.kit import imgui
from omni.kit.mainwindow import get_main_window
from omni.kit.viewport.utility import get_active_viewport_window
from pxr import Gf, Sdf, UsdGeom

from . import ROBOT
from .motion import AXES, FLEX, begin_drag
from .pose_panel import PosePanel
from .skills import Skills, has_skills
from .tactile import FIT, Touch, publish
from .viewer_style import ACCENT, BOLD, CENTER, INK, LINE, SOFT, WHITE, inset, panel


def motion_bar(pose):
    bar = panel("Motion", 900, 240)
    buttons = {}
    drag = None

    def press(key, x, y, button, *_):
        nonlocal drag
        if button == 0:
            pose.skills.takeover(pose.side)
            drag = (key, x, begin_drag(pose.stage, pose.edits, pose.side, key), None)

    def move(x, *_args, release=False):
        nonlocal drag
        if drag is None:
            return
        key, start, apply, last = drag
        widget = buttons[key]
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
                pose.refresh()
                pose.info.text = f"{key}   {value:+.1f} {unit}"
            else:
                pose.info.checked = True
                pose.info.text = f"{key}   Limit"
            drag = (key, start, apply, dx)
        if release:
            drag = None
            widget.checked = False
            pose.focus(pose.selected)

    def group(keys, width, hint):
        with ui.HStack(width=ui.Fraction(width), spacing=4):
            for key in keys:
                buttons[key] = ui.Button(
                    f"- {key} +",
                    name=key if key in FLEX else "pose",
                    identifier="jog_" + key,
                    tooltip=hint,
                    mouse_pressed_fn=partial(press, key),
                    mouse_moved_fn=move,
                    mouse_released_fn=partial(move, release=True),
                )

    with bar.frame, inset(16, 10), ui.VStack(spacing=5):
        pose.build_direct()
        with ui.HStack(height=31, spacing=10):
            group(AXES[:3], 3, "World position. Click either half for 2 mm or drag.")
            group(AXES[3:], 3, "World rotation. Click either half for 1 degree or drag.")
            group(FLEX, 7, "Drag left to open or right to curl. Click for 2 degrees.")

    def resize(width):
        pose.resize(width, inline=True)
        for key, button in buttons.items():
            button.text = (
                f"- {key} +"
                if width >= 800
                else (f"-{key}+" if width >= 680 or key in AXES else key)
            )

    bar.set_width_changed_fn(resize)
    return bar


def scene_name(task):
    if task == "cube_reorient":
        return "Cube · Single Hand"
    spellings = {"dimm": "DIMM", "dj": "DJ", "dslr": "DSLR", "sop": "SOP"}
    return " ".join(spellings.get(word, word.title()) for word in task.split("_"))


def scene_bar(main, scenes, index, set_view, reset):
    menu_bar = get_main_window().get_main_menu_bar()
    status_bar = get_main_window().get_status_bar_frame()
    toolbar = ui.Workspace.get_window("Main ToolBar")
    # Kit 107.3 exposes its in-viewport menu through the layer lookup.
    find_layer = getattr(main, "_find_viewport_layer", None)
    menubar = find_layer("Menubar", "menubar") if find_layer else None
    # Only change the running window's splitters and popup highlights.
    gui = imgui.acquire_imgui()
    theme = carb.settings.get_settings().get_as_string("/persistent/app/window/uiStyle")
    original = getattr(imgui.StyleColorsPreset, theme, imgui.StyleColorsPreset.NvidiaDark)
    chrome = [item for item in (menu_bar, status_bar, toolbar, menubar) if item and item.visible]

    def show_tools(show):
        gui.set_style_colors(
            gui.get_style(), original if show else imgui.StyleColorsPreset.NvidiaLight
        )
        for item in chrome:
            item.visible = show
        main.dock_tab_bar_enabled = show
        kit.checked = show

    header = panel("Scene", 1100, 68)
    with header.frame, inset(20, 0), ui.VStack():
        ui.Spacer()
        with ui.HStack(height=36, spacing=12):
            with inset(7, 7, ACCENT, 10, width=36), ui.HStack(spacing=3):
                for h in (12, 22, 16, 9):
                    with ui.VStack():
                        ui.Spacer()
                        ui.Rectangle(
                            height=h, style={"background_color": WHITE, "border_radius": 2}
                        )
                        ui.Spacer()
            brand = ui.Label(
                "RevoBench", width=126, style={"font_size": 25, "color": INK, "font": BOLD}
            )
            ui.Rectangle(width=1, style={"background_color": LINE})
            ui.Label("Scene", width=46, alignment=CENTER)
            with ui.VStack(width=265):
                ui.Spacer()
                menu = ui.ComboBox(
                    index, *(scene_name(s.stem) for s in scenes), identifier="scene", height=28
                )
                ui.Spacer()
            ui.Spacer()
            with inset(4, 4, SOFT, 9, width=188), ui.HStack(spacing=2):
                views = {
                    name: ui.Button(
                        name,
                        name="segment",
                        identifier="view_" + name,
                        clicked_fn=partial(set_view, name),
                    )
                    for name in ("Overview", "Detail")
                }
                views["Overview"].checked = True
            ui.Spacer()
            span_label = ui.Label("Wrist span", width=74, alignment=CENTER)
            span = ui.Label(
                "",
                name="section",
                width=78,
                identifier="wrist_span",
                tooltip="Distance between the two hand bases",
            )
            kit = ui.Button(
                "Kit tools",
                width=94,
                identifier="kit_tools",
                clicked_fn=lambda: show_tools(not kit.checked),
            )
            ui.Button(
                "Reset scene",
                width=112,
                identifier="reset_pose",
                clicked_fn=reset,
                tooltip="Stop skills and restore the initial robot and object poses",
            )
        ui.Spacer()

    def fit_header(width):
        brand.visible = width >= 1010
        span_label.visible = span.visible = width >= 1190

    header.set_width_changed_fn(fit_header)
    return header, menu, views, span, show_tools


def run(app, scenes, index):
    initial = scenes[index]
    scenes = sorted(scenes, key=lambda p: (not has_skills(p.stem), scene_name(p.stem).lower()))
    index = scenes.index(initial)
    stage = omni.usd.get_context().get_stage()
    main = get_active_viewport_window()
    viewport = main.viewport_api
    original_fill = viewport.fill_frame
    original_padding = main.padding_x, main.padding_y
    views = {}

    def set_view(name):
        viewport.camera_path = "/OmniverseKit_Persp"
        detail = stage.GetPrimAtPath("/World/Detail")
        if name == "Detail" and detail:
            matrix = UsdGeom.XformCache().GetLocalToWorldTransform(detail)
            eye = matrix.ExtractTranslation()
            # A USD camera looks down its local -Z even without a Kit orbit target.
            center = detail.GetAttribute("omni:kit:centerOfInterest")
            target = matrix.Transform(
                center.Get() if center and center.HasValue() else Gf.Vec3d(0, 0, -1)
            )
        else:
            layer = Sdf.Layer.FindOrOpen(str(scenes[index]))
            view = layer.customLayerData["cameraSettings"]["Perspective"]
            eye, target = view["position"], view["target"]
            # The overview was framed at 16:9. Preserve its vertical framing
            # and move closer to the same target in scenes without a detail camera.
            scale = max(1.0, main.width / max(1, main.height) * 9 / 16)
            if name == "Detail":
                scale *= 0.8
            eye = target + (eye - target) * scale
        set_camera_view(eye, target, viewport_api=viewport)
        for label, button in views.items():
            button.checked = label == name

    edits = Sdf.Layer.CreateAnonymous("motion")

    def load():
        # All scenes share the robot and the three calibrated cameras.
        layer = Sdf.Layer.FindOrOpen(str(scenes[index]))
        if not layer:
            raise SystemExit(f"Could not open {scenes[index].name}")
        edits.Clear()
        stage.GetSessionLayer().subLayerPaths = [edits.identifier, layer.identifier]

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
        ui.Label(label, name="section", height=24, alignment=CENTER)
        product = rep.create.render_product(cameras[key], resolution, render_vars=["LdrColor"])
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product.path)
        image = ui.ByteImageProvider()
        ui.ImageWithProvider(image, fill_policy=FIT, height=ui.Fraction(height))
        feeds.append((product, rgb, image))

    def refresh(streaming=False):
        pose.update()
        cache = UsdGeom.XformCache()
        left, right = [
            cache.GetLocalToWorldTransform(
                stage.GetPrimAtPath(f"{ROBOT}/{side}_hand_base_link")
            ).ExtractTranslation()
            for side in ("left", "right")
        ]
        span.text = f"{(left - right).GetLength() * 1000:.0f} mm"
        if tabs["Cameras"].checked and (not streaming or preview_frames < 3):
            refresh_previews()

    def reset():
        skills.close()
        edits.Clear()
        pose.clear()
        refresh()

    def switch(page):
        for name, area in panels.items():
            area.visible = tabs[name].checked = name == page
        refresh_previews()
        pose.expanded = page == "Pose"
        if pose.expanded:
            pose.update()

    window = panel("RevoBench", 560, 740)
    with window.frame, inset(20, 16), ui.VStack(spacing=14):
        with inset(4, 4, SOFT, 10, height=42), ui.HStack(spacing=3):
            tabs = {
                name: ui.Button(
                    name,
                    name="segment",
                    identifier="tab_" + name,
                    clicked_fn=partial(switch, name),
                )
                for name in ("Cameras", "Tactile", "Pose")
            }
        panels = {}
        with ui.ZStack():
            panels["Pose"] = ui.VStack(spacing=7, visible=False)
            with ui.VStack(spacing=8, visible=False) as panels["Cameras"]:
                camera("Head camera", "cam_head", (640, 480), 3)
                with ui.HStack(height=ui.Fraction(2), spacing=8):
                    for side in ("left", "right"):
                        with ui.VStack(spacing=6):
                            camera(side.title() + " wrist", "cam_" + side, (320, 320))
            with ui.VStack(spacing=4, visible=False) as panels["Tactile"]:
                touch = Touch(stage)

        ui.Rectangle(height=1, style={"background_color": LINE})
        with ui.VStack(height=0, spacing=4):
            skills = Skills(stage, edits, touch, refresh)
    skills.select(scenes[index].stem)
    with panels["Pose"]:
        pose = PosePanel(stage, edits, skills, refresh)
    bar = motion_bar(pose)

    def fit_pose(height):
        panels["Pose"].spacing = 3 if height < 710 else 7

    window.set_width_changed_fn(pose.resize)
    window.set_height_changed_fn(fit_pose)

    # Kit builds the dockable editor windows over the first few frames.
    for _ in range(6):
        app.update()
    header, menu, views, span, show_tools = scene_bar(main, scenes, index, set_view, reset)
    pose.select("right")
    new_scene = False
    selection = menu.model.get_item_value_model()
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
        show_tools(False)
        viewport.fill_frame = True
        main.padding_x = main.padding_y = 0
        app.update()
        dock = ui.Workspace.get_window("Viewport")
        header.dock_in(dock, ui.DockPosition.TOP, 68 / main.height)
        app.update()
        window.dock_in(dock, ui.DockPosition.RIGHT, 0.38)
        app.update()
        bar.dock_in(dock, ui.DockPosition.BOTTOM, min(0.36, 248 / main.height))
        app.update()
        for item in (bar, window, header, main):
            item.dock_tab_bar_enabled = False
            item.dock_tab_bar_visible = False
        app.update()
        set_view("Overview")
        # Initialize Replicator while all products are still active. Waiting
        # until after a manual edit can stall its first asset-loading pass.
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
        switch("Cameras")
        refresh()
        while app.is_running() and window.visible:
            start = monotonic()
            app.update()
            if selection.as_int != index:
                index = selection.as_int
                skills.select(scenes[index].stem)
                load()
                set_view("Overview")
                touch.reset()
                pose.clear()
                new_scene = True
                refresh()
            try:
                if skills.update():
                    refresh(streaming=True)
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
            # Kit's limiter only times app.update(). Include physics and sensors
            # in the same 30 Hz frame budget so a slow frame never sleeps twice.
            remaining = 1 / 30 - (monotonic() - start)
            if remaining > 0:
                sleep(remaining)
    finally:
        skills.close()
        show_tools(True)
        viewport.fill_frame = original_fill
        main.padding_x, main.padding_y = original_padding
        header.destroy()
        bar.destroy()
        for _, rgb, _ in feeds:
            rgb.detach()
        for product, _, _ in feeds:
            product.destroy()
        window.destroy()
        for name in hidden:
            ui.Workspace.show_window(name, True)
