"""Run the real Skills scheduler against lightweight UI and simulation doubles."""

import ast
import hashlib
import importlib.util
import json
import sys
import unittest
from contextlib import contextmanager
from functools import partialmethod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from tools import record_tabletop_viewer
from tools import record_viewer as recorder

try:
    import imageio_ffmpeg
except ImportError:
    imageio_ffmpeg = None

SRC = Path(__file__).resolve().parents[1] / "src/revobench"
SCENES = [
    "assembly_bench",
    "beanbag_toss",
    "coin_roll",
    "solve_burr_puzzle",
    "cube_reorient",
    "double_dice_reorient",
    "bun_weighing",
    "desk_organization",
    "make_burger",
    "fruit_basket",
    "lift_bucket",
    "open_fridge",
    "plug_charger",
    "rotate_knob",
    "bakery_tongs",
    "folder_store_pen",
    "fridge_drinks",
    "kitchen",
    "lift_pot_lid",
    "open_book",
    "sop_lab_pipetting",
    "insert_pipette",
    "install_dimm_power_on",
    "swap_dslr_lens",
    "type_text",
]


def controller_module(path):
    """Read literal UI declarations without importing PhysX, including inherited actions."""
    module = MagicMock()
    classes = {}
    for node in ast.parse(path.read_text(encoding="utf8")).body:
        if not isinstance(node, ast.ClassDef):
            continue
        bases = tuple(
            classes[b.id] for b in node.bases if isinstance(b, ast.Name) and b.id in classes
        )
        cls = classes[node.name] = type(node.name, bases, {})
        for field in node.body:
            if isinstance(field, ast.Assign) and isinstance(field.targets[0], ast.Name):
                name = field.targets[0].id
                if name in ("actions", "faces", "examples"):
                    setattr(cls, name, ast.literal_eval(field.value))
        setattr(module, node.name, cls)
    return module


def tabletop_tasks():
    """Read TASKS and the actual button titles without loading the Kit extensions."""
    classes = {}
    package = SRC / "tabletop"
    for node in ast.parse((package / "__init__.py").read_text(encoding="utf8")).body:
        if isinstance(node, ast.ImportFrom) and node.level:
            module = controller_module(package / f"{node.module}.py")
            for name in node.names:
                classes[name.name] = getattr(module, name.name)
        if isinstance(node, ast.Assign) and node.targets[0].id == "TASKS":
            return {
                key.value: classes[value.id]
                for key, value in zip(node.value.keys, node.value.values, strict=True)
            }
    raise AssertionError("No tabletop registrations")


@contextmanager
def mock_panel():
    path = SRC / "skills.py"
    modules = {}
    for node in ast.parse(path.read_text(encoding="utf8")).body:
        if isinstance(node, ast.ImportFrom) and node.level and node.module != "tabletop":
            modules["revobench." + node.module] = controller_module(SRC / f"{node.module}.py")
    modules["revobench.appliances"].Kettle = controller_module(SRC / "kettle_lid.py").Kettle
    modules["revobench.tabletop"] = SimpleNamespace(TASKS=tabletop_tasks())
    modules["revobench.beanbag"] = MagicMock()
    modules["revobench.coin_roll"] = MagicMock()
    ui = MagicMock()
    ui.Button.side_effect = lambda title, **kw: SimpleNamespace(text=title, **kw)
    ui.Label.side_effect = lambda title, **kw: SimpleNamespace(text=title, tooltip="", **kw)

    def text_input(**kw):
        model = SimpleNamespace()
        model.set_value = lambda value: setattr(model, "as_string", value)
        return SimpleNamespace(model=model, **kw)

    def combo(index, *items, **kw):
        selection = SimpleNamespace(as_int=index)
        return SimpleNamespace(
            model=SimpleNamespace(get_item_value_model=lambda: selection), items=items, **kw
        )

    ui.StringField.side_effect = text_input
    ui.ComboBox.side_effect = combo
    modules["omni"] = SimpleNamespace(ui=ui)
    with patch.dict(sys.modules, modules):
        spec = importlib.util.spec_from_file_location("revobench.skills", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.checkpoint = lambda: path  # Simulate an installed teacher.
        module.BunWeighing.hint = "Target"
        module.BunWeighing.grams = 0
        module.BunWeighing.parse_grams = int
        module.BunWeighing.capacity = 4
        yield module


def select(panel, name):
    touch = MagicMock()
    touch.select.side_effect = lambda target: setattr(touch, "selected_target", target)
    touch.bind.return_value = touch.sensor
    touch.sensor.hands.__getitem__.return_value.pressure.samples.max.return_value = 1
    skills = panel.Skills(MagicMock(), MagicMock(), touch, MagicMock())
    skills.select(name)
    # Start on deliberately different UI values so default faces, hand and mode
    # cannot make a missing setter look successful.
    for field in skills.inputs:
        if hasattr(field, "items"):
            field.model.get_item_value_model().as_int = 0 if name == "coin_roll" else 2
        else:
            field.model.set_value("")
    recorder.configure(skills, recorder.ALL_RECIPES[name])
    return skills


def simulate(skills):
    # Each generator must run to exhaustion, even when the panel closes its
    # private stage at the end. Keep the result fields that the recorder checks.
    task = skills.controller()
    session = MagicMock(task=task, clock=0)
    task.target = "test"
    task.completed, task.results, task.count = set(), {}, 0
    if skills.scene == "assembly_bench":
        task.targets = ("nut", "gear40", "plug")
    if skills.scene == "install_dimm_power_on":
        task.power = MagicMock()
    indices = []

    def run(sim, index):
        assert sim is session
        indices.append(index)
        for _ in range(6):
            sim.clock += 8
            yield "Running"
        if skills.scene == "assembly_bench":
            task.completed.add(index)
            task.results[task.targets[index]] = {"passed": True}
        elif skills.scene == "cube_reorient":
            assert task.examples == (recorder.CUBE_EXAMPLE,) and task.depth == 0
            task.seed = task.examples[0][0]
            task.tracker = SimpleNamespace(solved=bool(index))
        elif skills.scene == "double_dice_reorient":
            task.up = lambda: task.faces
        elif skills.scene == "type_text":
            task.output = task.text
        elif skills.scene == "bun_weighing":
            task.count = (3, 4, 3)[index]
            if index:
                task.grams = 50 if index == 1 else 36
            task.result = task.grams
        elif skills.scene == "desk_organization":
            task.off = index == 4
        elif skills.scene in recorder.TABLETOP or skills.scene == "coffee_handle_turn":
            task.frames = ["Running"] * 6
            task.result = {"verified": True}

    task.run = run
    return session, indices


def drive(panel, skills, recipe):
    metrics, steps = {}, []
    now = 0
    with patch.object(panel, "monotonic", lambda: now):
        for dt in recorder.play(skills, recipe, metrics, steps):
            now += dt
            skills.update()
    assert steps == list(recipe.actions)
    return metrics


def make_clip(path, bad_frame=None):
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (480, 160),
        fps=30,
        codec="libx264",
        quality=8,
        macro_block_size=2,
        output_params=["-movflags", "+faststart", "-preset", "veryfast"],
    )
    writer.send(None)
    for i in range(21):
        image = Image.new("RGB", (480, 160), (20 + i * 10, 60, 90))
        if bad_frame and i == 10:
            image.paste(bad_frame, (0, 0, 480, 160))
            if bad_frame == "gray":
                image.paste("blue", (340, 0, 480, 160))  # Visible UI beside a blank viewport.
        else:
            image.paste("white", (80, 33, 126, 72))
        writer.send(image.tobytes())
    writer.close()


class RecorderTests(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual(len(recorder.RECIPES), 25)
        self.assertEqual(set(recorder.RECIPES), set(SCENES))
        for scene in SCENES:
            self.assertTrue((SRC / "scenes" / f"{scene}.usda").is_file())
        self.assertFalse(recorder.RECIPES["make_burger"].detail)
        self.assertTrue(recorder.RECIPES["assembly_bench"].detail)
        self.assertNotIn(
            'def Camera "Detail"', (SRC / "scenes/coin_roll.usda").read_text(encoding="utf8")
        )

    def check_live_camera(self, present, detail, expected):
        stage = MagicMock()
        stage.GetPrimAtPath.return_value.IsValid.return_value = present
        viewport = SimpleNamespace(camera_path="/OmniverseKit_Persp")
        recipe = recorder.Recipe(("Test",), detail=detail)
        self.assertEqual(recorder.choose_camera(stage, viewport, recipe), expected)
        self.assertEqual(viewport.camera_path, expected)
        stage.GetPrimAtPath.assert_called_once_with("/World/Detail")

    test_detail_camera = partialmethod(check_live_camera, True, True, "/World/Detail")
    test_missing_camera = partialmethod(check_live_camera, False, True, "/OmniverseKit_Persp")
    test_disabled_camera = partialmethod(check_live_camera, True, False, "/OmniverseKit_Persp")

    def test_empty_camera_left_by_kit_on_scene_change(self):
        stage = MagicMock()
        camera = stage.GetPrimAtPath.return_value
        camera.IsValid.return_value = True
        camera.GetAttribute.return_value.Get.return_value = None
        viewport = SimpleNamespace(camera_path="/OmniverseKit_Persp")
        self.assertEqual(
            recorder.choose_camera(stage, viewport, recorder.RECIPES["coin_roll"]),
            viewport.camera_path,
        )
        self.assertEqual(viewport.camera_path, "/OmniverseKit_Persp")
        camera.GetAttribute.assert_called_once_with("xformOpOrder")

    def check_session_view(self, scene, focal):
        from pxr import Gf, Sdf, Usd

        stage = Usd.Stage.CreateInMemory()
        layer = Sdf.Layer.FindOrOpen(str(SRC / "scenes" / f"{scene}.usda"))
        motion = Sdf.Layer.CreateAnonymous("motion")
        session = stage.GetSessionLayer()
        session.subLayerPaths = [motion.identifier, layer.identifier]
        camera = stage.GetPrimAtPath(recorder.DETAIL)
        lens = camera.GetAttribute("focalLength")
        transform = camera.GetAttribute("xformOp:transform")
        original = lens.Get(), transform.Get()
        viewport = SimpleNamespace(camera_path="/OmniverseKit_Persp")
        recipe = recorder.RECIPES[scene]
        self.assertEqual(recipe.detail_view is not None, scene == "fridge_drinks")
        name = recorder.choose_camera(stage, viewport, recipe)
        motion.Clear()
        if focal is None:
            self.assertEqual(name, "/OmniverseKit_Persp")
            self.assertEqual(list(session.subLayerPaths), [motion.identifier, layer.identifier])
        else:
            self.assertEqual(name, recorder.DETAIL)
            self.assertEqual(lens.Get(), focal)
            self.assertTrue(lens.GetPropertyStack()[0].layer.anonymous)
            if recipe.detail_view is None:
                self.assertEqual(transform.Get(), original[1])
            else:
                eye, target = (Gf.Vec3d(*point) for point in recipe.detail_view)
                pose = transform.Get()
                self.assertTrue(Gf.IsClose(pose.ExtractTranslation(), eye, 1e-8))
                self.assertTrue(
                    Gf.IsClose(
                        pose.TransformDir(-Gf.Vec3d.ZAxis()), (target - eye).GetNormalized(), 1e-8
                    )
                )
        # Simulate Viewer.load replacing the session layers on a scene switch.
        session.subLayerPaths = [motion.identifier, layer.identifier]
        self.assertEqual((lens.Get(), transform.Get()), original)
        self.assertFalse(layer.dirty)
        self.assertFalse(stage.GetRootLayer().dirty)

    test_session_view_assembly_bench = partialmethod(check_session_view, "assembly_bench", 16)
    test_session_view_lift_bucket = partialmethod(check_session_view, "lift_bucket", None)
    test_session_view_fridge_drinks = partialmethod(check_session_view, "fridge_drinks", 18)
    test_session_view_folder_store_pen = partialmethod(check_session_view, "folder_store_pen", 12)
    test_session_view_bun_weighing = partialmethod(check_session_view, "bun_weighing", 15)
    test_session_view_cube_reorient = partialmethod(check_session_view, "cube_reorient", 17)
    test_session_view_double_dice_reorient = partialmethod(
        check_session_view, "double_dice_reorient", None
    )

    def test_cli(self):
        self.assertEqual(recorder.parse_args([]).scenes, list(recorder.RECIPES))
        args = recorder.parse_args(["coin_roll", "make_burger", "--gpu", "6", "--output", "videos"])
        self.assertEqual(args.scenes, ["coin_roll", "make_burger"])
        self.assertEqual(args.gpu, 6)
        self.assertEqual(args.output, Path("videos"))
        for invalid in (["unknown"], ["--gpu", "-1"], ["coin_roll"] * 2):
            with self.assertRaises(SystemExit):
                recorder.parse_args(invalid)

    def test_all_scenes_is_explicit(self):
        args = recorder.parse_args(["--all"])
        self.assertEqual(args.scenes, list(recorder.ALL_RECIPES))
        self.assertEqual(args.pip, "adaptive")
        self.assertEqual(args.output, Path("build/viewer"))
        with self.assertRaises(SystemExit):
            recorder.parse_args(["--all", "lift_carton"])

    def test_tabletop_entry_point(self):
        kit = MagicMock()
        app = kit.SimulationApp.return_value
        with patch.dict(sys.modules, {"isaacsim": kit}), patch.object(recorder, "record") as run:
            record_tabletop_viewer.main([])
            self.assertEqual(run.call_args.args[0], app)
            args = run.call_args.args[1]
            self.assertEqual(args.scenes, list(tabletop_tasks()))
            self.assertEqual(args.output, Path("build/tabletop/viewer"))
            self.assertEqual(args.pip, "adaptive")
            self.assertEqual(recorder.FPS, 30)
            app.close.assert_called_once()

            scenes = ["proposal_27_reindex_tubes", "slide_utility_knife"]
            record_tabletop_viewer.main(
                [*scenes, "--output", "videos", "--gpu", "3", "--pip", "always"]
            )
            args = run.call_args.args[1]
            self.assertEqual(args.scenes, scenes)
            self.assertEqual(args.output, Path("videos"))
            self.assertEqual(kit.SimulationApp.call_args.args[0]["active_gpu"], 3)
            self.assertEqual(args.pip, "always")

    def test_tabletop_rejects_invalid_selection_before_kit(self):
        for invalid in (["lift_carton"], ["slide_utility_knife"] * 2, ["--gpu", "-1"]):
            with self.subTest(argv=invalid), self.assertRaises(SystemExit):
                record_tabletop_viewer.main(invalid)

    def test_tabletop_keeps_global_camera_even_with_inset_off(self):
        viewer = MagicMock()
        package = SimpleNamespace(
            __file__=str(SRC / "__init__.py"), skills=MagicMock(), viewer=viewer
        )
        modules = {"isaacsim": MagicMock(), "revobench": package}
        folder = self.enterContext(TemporaryDirectory())
        with patch.dict(sys.modules, modules), patch.object(recorder, "Capture") as capture:
            capture.return_value.name = None
            record_tabletop_viewer.main(
                ["--pip", "off", "--output", folder, "slide_utility_knife"]
            )
        viewer.PipController.assert_called_once_with("off")
        # A missing controller would select the legacy Detail camera in Capture.
        pip = viewer.PipController.return_value
        for factory in (capture, viewer.run):
            self.assertIs(factory.call_args.kwargs["pip_controller"], pip)

    def test_viewport_wait_skips_initial_callback(self):
        capture = recorder.Capture.__new__(recorder.Capture)
        capture.app = MagicMock()
        capture.render_waits = []
        viewport = MagicMock()

        def subscribe(callback):
            callback(viewport)
            capture.app.update.side_effect = lambda: callback(viewport)

        viewport.subscribe_to_frame_change.side_effect = subscribe
        capture.wait_for_viewport(viewport)
        self.assertEqual(capture.render_waits, [5])
        with self.assertRaisesRegex(RuntimeError, "viewport"):
            capture.app.update.side_effect = None
            capture.wait_for_viewport(MagicMock())


class SkillsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = cls.enterClassContext(mock_panel())

    def check_controller(self, scene):
        panel = self.panel
        recipe = recorder.RECIPES[scene]
        skills = select(panel, scene)
        if scene in ("desk_organization", "make_burger"):
            self.assertEqual(recipe.actions, (skills.run_all.text,))
            self.assertEqual(recipe.actions, ("Run All",))
        else:
            self.assertEqual(recipe.actions, skills.controller.actions)
        session, indices = simulate(skills)
        with patch.object(panel, "Manipulation", return_value=session) as create:
            metrics = drive(panel, skills, recipe)
        create.assert_called_once()
        self.assertEqual(indices, list(range(len(skills.controller.actions))))
        self.assertEqual(metrics["physics_steps"], 48 * len(indices))
        if scene == "cube_reorient":
            self.assertEqual(skills.inputs[0].items[recipe.inputs[0]], "Examples")
            self.assertTrue(metrics["solved"])
            self.assertIn(metrics["example"], skills.controller.examples)
        elif scene == "double_dice_reorient":
            self.assertEqual(metrics["faces"], (2, 5))
        elif scene == "type_text":
            self.assertEqual(metrics["text"], "RevoBench")
        elif scene == "bun_weighing":
            self.assertEqual(metrics["grams"], [36, 50, 36])
        elif scene == "assembly_bench":
            self.assertEqual(list(metrics["panel_contact_frames"]), ["nut", "gear40", "plug"])
        elif scene in ("desk_organization", "make_burger"):
            self.assertEqual(metrics["actions"], list(skills.controller.actions))

    def test_beanbag_continuous_has_six_verified_catches(self):
        panel = self.panel
        skills = select(panel, "beanbag_toss")
        factory = sys.modules["revobench.beanbag"].Beanbag
        session = factory.return_value = MagicMock(side="right", skill="pickup", complete=True)

        def step():
            if session.skill != "pickup":
                session.side = "left" if session.side == "right" else "right"
            return True

        session.step.side_effect = step
        session.resume.side_effect = lambda key: setattr(session, "skill", key)
        metrics = drive(panel, skills, recorder.RECIPES[skills.scene])
        factory.assert_called_once_with(skills.stage, skills.edits, "pickup", pickup_hand="right")
        throws = [c.args[0] for c in session.resume.call_args_list]
        self.assertEqual(throws, ["right_to_left", "left_to_right"] * 3)
        self.assertEqual(metrics, {"holding": "right", "catches": 6})
        skills.beanbag_catches = 5
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            recorder.verify_step(skills, session, 1, "Continuous Toss", {})

    def test_coin_return_reuses_native_stage(self):
        panel = self.panel
        skills = select(panel, "coin_roll")
        factory = sys.modules["revobench.coin_roll"].CoinRoll
        session = factory.return_value = MagicMock(
            toss=False,
            complete=True,
            can_return=False,
            returning=False,
            reached=4,
            flips=3,
            hold=120,
            flight=100,
            caught=True,
            direction="right",
        )

        def toss():
            session.toss = True
            session.can_return = not session.returning

        def roll_back():
            session.toss = False
            session.returning = True

        session.step.return_value = True
        session.start_toss.side_effect = toss
        session.start_return.side_effect = roll_back
        metrics = drive(panel, skills, recorder.RECIPES[skills.scene])
        factory.assert_called_once_with(skills.stage, skills.edits, "right", "right")
        session.start_return.assert_called_once()
        self.assertEqual(session.start_toss.call_count, 2)
        self.assertEqual(metrics["left_roll_flips"], 3)
        self.assertEqual(metrics["right_roll_flips"], 3)
        session.caught = False
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            recorder.verify_step(skills, session, 2, "Toss to R", {})

    def check_assembly_feedback(self, failure):
        panel = self.panel
        skills = select(panel, "assembly_bench")
        session, _ = simulate(skills)
        if failure == "stale_target":
            skills.touch.select.side_effect = None
            skills.touch.selected_target = "fixture"
        else:
            skills.touch.sensor.hands.__getitem__.return_value.pressure.samples.max.return_value = 0
        with (
            patch.object(panel, "Manipulation", return_value=session),
            self.assertRaisesRegex(RuntimeError, "not following nut|unverified Thread Nut"),
        ):
            drive(panel, skills, recorder.RECIPES[skills.scene])

    test_assembly_stale_target = partialmethod(check_assembly_feedback, "stale_target")
    test_assembly_no_pressure = partialmethod(check_assembly_feedback, "no_pressure")

    def test_clock_and_holds(self):
        panel = self.panel
        skills = select(panel, "lift_pot_lid")
        session, _ = simulate(skills)
        steps, ticks, now = [], [], 0
        with (
            patch.object(panel, "Manipulation", return_value=session),
            patch.object(panel, "monotonic", lambda: now),
        ):
            for dt in recorder.play(skills, recorder.RECIPES[skills.scene], {}, steps):
                now += dt
                before = session.clock
                skills.update()
                ticks.append((session.clock - before) // 8)
        # Three pairs of ticks per simulated action, plus the completion callback.
        self.assertEqual(steps, ["Lift Lid", "Lower Lid"])
        self.assertEqual(ticks, [0] * 10 + [2, 2, 2, 0] + [0] * 10 + [2, 2, 2, 0] + [0] * 17)

    def check_invalid_step(self, failure):
        panel = self.panel
        skills = select(panel, "double_dice_reorient")
        task = MagicMock()
        task.run.return_value = iter(["Moving"] * 100)
        session = MagicMock(task=task)
        recipe = recorder.Recipe(("Turn",), timeout_s=1)
        with patch.object(panel, "Manipulation", return_value=session):
            timeline = recorder.play(skills, recipe, {}, [])
            for _ in range(10):
                self.assertEqual(next(timeline), 1 / 30)
            if failure == "disabled":
                skills.buttons[0].enabled = False
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    next(timeline)
                return
            self.assertAlmostEqual(next(timeline), 1 / 60 + 1e-6)
            if failure == "error":
                skills.error(RuntimeError("Lost grip"))
            elif failure == "stopped":
                skills.close()
            elif failure == "wrong_result":
                skills.running = False
                skills.sequence = None
                skills.status.text = "Top faces   ·   Left 2   Right 5"
                task.up.return_value = (1, 1)
            with self.assertRaisesRegex(RuntimeError, "Lost grip|unverified|timed out"):
                list(timeline)

    test_reject_disabled = partialmethod(check_invalid_step, "disabled")
    test_reject_error = partialmethod(check_invalid_step, "error")
    test_reject_stopped = partialmethod(check_invalid_step, "stopped")
    test_reject_timeout = partialmethod(check_invalid_step, "timeout")
    test_reject_wrong_result = partialmethod(check_invalid_step, "wrong_result")


# Keep every scene independently selectable in both unittest and pytest.
for scene in SCENES:
    if scene not in ("beanbag_toss", "coin_roll"):
        setattr(
            SkillsTests,
            f"test_controller_{scene}",
            partialmethod(SkillsTests.check_controller, scene),
        )


@unittest.skipUnless(imageio_ffmpeg is not None, "video tests require imageio-ffmpeg")
class EncodingTests(unittest.TestCase):
    def check_swapchain(self, scene, interrupt):
        """Run the Viewer callback, retaining the real encoder and asynchronous frame order."""
        panel = self.enterContext(mock_panel())
        tmp_path = Path(self.enterContext(TemporaryDirectory()))
        app, viewport, renderer, switch = (MagicMock() for _ in range(4))
        viewport.camera_path = "/OmniverseKit_Persp"
        modules = {
            "omni.kit.viewport.utility": SimpleNamespace(get_active_viewport=lambda: viewport),
            "omni.kit.renderer_capture": SimpleNamespace(
                acquire_renderer_capture_interface=lambda: renderer
            ),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        self.enterContext(patch.object(recorder, "WINDOW", (480, 160)))

        def subscribe(callback):
            app.update.side_effect = lambda: callback(viewport)

        viewport.subscribe_to_frame_change.side_effect = subscribe

        def capture_frame(path):
            image = Image.new("RGB", recorder.WINDOW, "#356789")
            image.paste("white", (80, 33, 126, 72))
            image.save(path)

        renderer.capture_next_frame_swapchain.side_effect = capture_frame
        skills = select(panel, scene)
        skills.stage.GetPrimAtPath.return_value.GetAttribute.return_value.Get.return_value = 18.125
        session, _ = simulate(skills)
        capture = recorder.Capture(app, tmp_path, [skills.scene], tmp_path)
        self.enterContext(patch.object(panel, "monotonic", lambda: capture.clock))
        self.enterContext(patch.object(panel, "Manipulation", return_value=session))
        try:
            while capture(skills, switch, None, []):
                skills.update()
                if interrupt and skills.running:
                    skills.error(RuntimeError("Grip lost"))
                    with self.assertRaisesRegex(RuntimeError, "Grip lost"):
                        capture(skills, switch, None, [])
                    break
        finally:
            capture.close()
        switch.assert_called_once_with("Tactile")
        if interrupt:
            self.assertTrue((tmp_path / "open_fridge.partial.mp4").is_file())
            self.assertFalse((tmp_path / "open_fridge.mp4").exists())
            self.assertFalse((tmp_path / "open_fridge.json").exists())
        else:
            report = json.loads((tmp_path / f"{scene}.json").read_text(encoding="utf8"))
            self.assertEqual(report["steps_executed"], list(recorder.RECIPES[scene].actions))
            self.assertEqual(report["frames"], 31)
            self.assertEqual(renderer.wait_async_capture.call_count, 31)
            if scene == "lift_bucket":
                self.assertEqual(report["camera"], "/OmniverseKit_Persp")
                self.assertEqual(report["metrics"]["perspective_focal_length"], 18.125)
            else:
                self.assertEqual(report["camera"], "/World/Detail")
            self.assertEqual(report["render_waits_summary"]["mean"], 5)

    test_swapchain_detail = partialmethod(check_swapchain, "open_fridge", False)
    test_swapchain_interrupted = partialmethod(check_swapchain, "open_fridge", True)
    test_swapchain_perspective = partialmethod(check_swapchain, "lift_bucket", False)

    def test_sheet_and_verified_publication(self):
        tmp_path = Path(self.enterContext(TemporaryDirectory()))
        capture = recorder.Capture.__new__(recorder.Capture)
        capture.writer = None
        capture.folder, capture.name = tmp_path, "test"
        capture.path = tmp_path / "test.partial.mp4"
        capture.camera, capture.steps, capture.metrics = "/World/Detail", ["Test"], {}
        capture.names = iter(())
        capture.started = perf_counter()
        final = tmp_path / "test.mp4"
        skills = SimpleNamespace(status=SimpleNamespace(text="Test complete"))
        capture.render_waits = [5] * 21
        for color, error in (("black", "black frame"), ("gray", "blank viewport")):
            make_clip(capture.path, color)
            with self.assertRaisesRegex(RuntimeError, error):
                capture.finish(skills)
            self.assertFalse(final.exists())
            self.assertTrue(capture.path.exists())
        make_clip(capture.path)
        with self.assertRaisesRegex(RuntimeError, "expected 22"):
            recorder.contact_sheet(capture.path, "test", 22)
        self.assertFalse(capture.finish(skills))
        self.assertTrue(final.exists())
        self.assertFalse(capture.path.exists())
        report = json.loads(final.with_suffix(".json").read_text(encoding="utf8"))
        self.assertTrue(report["success"])
        self.assertEqual(report["frames"], 21)
        self.assertEqual(report["fps"], 30)
        self.assertEqual(report["duration_s"], 0.7)
        self.assertEqual(report["sha256"], hashlib.sha256(final.read_bytes()).hexdigest())
        self.assertEqual(report["render_waits_summary"], {"min": 5, "max": 5, "mean": 5})
        with Image.open(tmp_path / "test_sheet.jpg") as sheet:
            self.assertEqual(sheet.size, (960, 392))
            for i, sample in enumerate((1, 7, 14, 19)):
                x, y = (i % 2) * 480, (i // 2) * 196
                self.assertLess(abs(sheet.getpixel((x + 240, y + 96))[0] - (20 + 10 * sample)), 6)
                self.assertGreater(
                    sheet.crop((x, y, x + 480, y + 36)).convert("L").getextrema()[1], 200
                )


if __name__ == "__main__":
    unittest.main()
