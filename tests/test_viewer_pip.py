"""Exercise the native Viewer camera and skill contracts without starting Kit."""

import importlib.util
import sys
import unittest
from dataclasses import replace
from math import cos, radians
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom

from revobench.pip import (
    MAIN_CAMERA,
    PIP_CAMERA,
    PIP_SPECS,
    CameraView,
    PipSpec,
    author_camera,
    camera_transform,
    get_pip_spec,
    has_camera,
    perspective_view,
    pip_view,
    should_show_pip,
)
from tests.test_record_viewer import SRC, drive, mock_panel, select, simulate
from tools import record_viewer as recorder


class VisibilityTests(unittest.TestCase):
    def test_modes_and_idle(self):
        spec = PipSpec("Contact")
        for mode in ("manual", "off", "on", "always", "adaptive"):
            for enabled in (True, False):
                for running in (True, False):
                    with self.subTest(mode=mode, enabled=enabled, running=running):
                        self.assertEqual(
                            should_show_pip(
                                spec, enabled=enabled, running=running, status_text="", mode=mode
                            ),
                            enabled and mode != "off" and (running or mode != "adaptive"),
                        )
        with self.assertRaises(ValueError):
            should_show_pip(spec, enabled=True, running=True, status_text="", mode="typo")

    def test_adaptive_stages(self):
        spec = PipSpec("Contact", active_stages=("CONTACT", lambda s: s.endswith("Seated")))
        for text, match in (("Test / Contact", True), ("Seated", True), ("Ready", False)):
            for running in (True, False):
                self.assertEqual(
                    should_show_pip(
                        spec, enabled=True, running=running, status_text=text, mode="adaptive"
                    ),
                    running and match,
                )
                self.assertTrue(
                    should_show_pip(spec, enabled=True, running=running, status_text=text)
                )

    def test_contact_windows(self):
        for scene, action, phases in (
            (
                "coffee_handle_turn",
                "Unlock & Relock",
                ("Grasping", "Unlocking", "Lowering", "Inserting", "Locking"),
            ),
            ("lift_carton", "Move Carton", ("Gripping", "Lifting", "Carrying", "Placing")),
            (
                "proposal_55_roller_sponge",
                "Roll over sponge",
                ("Load", "Roll forward", "Reverse", "Roll back"),
            ),
        ):
            for stage in (*phases, "Approaching", "Settle", "Unload"):
                with self.subTest(scene=scene, stage=stage):
                    self.assertEqual(
                        should_show_pip(
                            get_pip_spec(scene),
                            enabled=True,
                            running=True,
                            status_text=f"{action}  /  {stage}",
                            mode="adaptive",
                        ),
                        stage in phases,
                    )


class CameraTests(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        self.motion = Sdf.Layer.CreateAnonymous("motion")
        self.lens = Sdf.Layer.CreateAnonymous("cameras")
        self.source = Sdf.Layer.FindOrOpen(str(SRC / "scenes/coffee_handle_turn.usda"))
        self.session = self.stage.GetSessionLayer()
        self.session.subLayerPaths = [
            self.lens.identifier,
            self.motion.identifier,
            self.source.identifier,
        ]

    def test_camera_isolation_and_scene_change(self):
        spec = get_pip_spec("coffee_handle_turn")
        settings = self.source.customLayerData["cameraSettings"]["Perspective"]
        spec = replace(spec, main_view=perspective_view(spec, settings))
        for main, path, view in (
            (True, MAIN_CAMERA, spec.main_view),
            (False, PIP_CAMERA, spec.view),
        ):
            self.assertLess(view.eye[1], view.target[1])
            self.assertEqual(author_camera(self.stage, self.lens, spec, main=main), path)
            camera = UsdGeom.Camera.Get(self.stage, path)
            matrix = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            eye, target = Gf.Vec3d(*view.eye), Gf.Vec3d(*view.target)
            self.assertTrue(Gf.IsClose(matrix.ExtractTranslation(), eye, 1e-8))
            self.assertTrue(
                Gf.IsClose(
                    matrix.TransformDir(-Gf.Vec3d.ZAxis()), (target - eye).GetNormalized(), 1e-8
                )
            )
            self.assertEqual(camera.GetFocalLengthAttr().Get(), view.focal_length)
            self.assertEqual(camera.GetFocalLengthAttr().GetPropertyStack()[0].layer, self.lens)
        self.motion.Clear()
        for path in (MAIN_CAMERA, PIP_CAMERA):
            self.assertTrue(self.stage.GetPrimAtPath(path))
        self.session.subLayerPaths = [self.motion.identifier, self.source.identifier]
        for path in (MAIN_CAMERA, PIP_CAMERA):
            self.assertFalse(self.stage.GetPrimAtPath(path))
        self.assertFalse(self.source.dirty)
        self.assertFalse(self.stage.GetRootLayer().dirty)
        for layer in (self.source, self.lens):
            with self.assertRaisesRegex(ValueError, "anonymous session"):
                author_camera(self.stage, layer, spec)

    def test_fallback_copies_detail_and_rejects_empty_cameras(self):
        spec = get_pip_spec("unknown_scene")
        self.assertEqual(spec.camera_path, "/World/Detail")
        self.assertTrue(has_camera(self.stage, spec))
        original = UsdGeom.Camera.Get(self.stage, spec.camera_path)
        path = author_camera(self.stage, self.lens, spec)
        copy = UsdGeom.Camera.Get(self.stage, path)
        self.assertEqual(copy.GetLocalTransformation(), original.GetLocalTransformation())
        self.assertEqual(copy.GetFocalLengthAttr().Get(), original.GetFocalLengthAttr().Get())
        self.assertFalse(self.source.dirty)
        self.session.subLayerPaths = [self.lens.identifier]
        self.assertFalse(has_camera(self.stage, spec))
        with Usd.EditContext(self.stage, self.lens):
            UsdGeom.Camera.Define(self.stage, spec.camera_path)
        self.assertFalse(has_camera(self.stage, spec))
        with self.assertRaisesRegex(ValueError, "No calibrated"):
            author_camera(self.stage, self.lens, spec)

    def test_focal_override_and_repeat_authoring(self):
        view = CameraView((1, 1, 1), (0, 0, 0))
        spec = PipSpec("Contact", view, main_view=view, main_focal_length=27)
        for _ in range(2):
            author_camera(self.stage, self.lens, spec, main=True)
            author_camera(self.stage, self.lens, spec)
        main = UsdGeom.Camera.Get(self.stage, MAIN_CAMERA)
        self.assertEqual(main.GetFocalLengthAttr().Get(), 27)
        self.assertEqual(len(main.GetOrderedXformOps()), 1)
        self.assertEqual(UsdGeom.Camera.Get(self.stage, PIP_CAMERA).GetFocalLengthAttr().Get(), 22)

    def test_focal_only_override_preserves_perspective_pose(self):
        view = CameraView((1.6, -0.2, 1.7), (0.0, 0.4, 1.08))
        original = UsdGeom.Camera.Define(self.stage, "/OmniverseKit_Persp")
        original.MakeMatrixXform().Set(camera_transform(view))
        original.CreateFocalLengthAttr().Set(18)
        spec = PipSpec("Fallback", main_focal_length=24)
        path = author_camera(self.stage, self.lens, spec, main=True)
        main = UsdGeom.Camera.Get(self.stage, path)
        self.assertEqual(main.GetLocalTransformation(), original.GetLocalTransformation())
        self.assertEqual(main.GetFocalLengthAttr().Get(), 24)
        self.assertEqual(original.GetFocalLengthAttr().Get(), 18)

    def test_fixed_camera_guard_observes_pose_and_lens(self):
        spec = replace(
            get_pip_spec("lift_carton"), main_view=CameraView((0.935, 1.925, 1.81), (0, 0.39, 1.03))
        )
        path = author_camera(self.stage, self.lens, spec, main=True)
        initial = recorder.camera_state(self.stage, path)
        author_camera(self.stage, self.lens, spec)
        self.assertEqual(recorder.camera_state(self.stage, path), initial)
        with Usd.EditContext(self.stage, self.lens):
            camera = UsdGeom.Camera.Get(self.stage, path)
            camera.GetFocalLengthAttr().Set(35)
            self.assertNotEqual(recorder.camera_state(self.stage, path), initial)
            camera.GetFocalLengthAttr().Set(initial["focal_length"])
            camera.MakeMatrixXform().Set(Gf.Matrix4d(1))
        self.assertNotEqual(recorder.camera_state(self.stage, path), initial)

    def test_original_perspective_and_complementary_views(self):
        self.assertEqual(PIP_SPECS.keys(), recorder.ALL_RECIPES.keys())
        for name in recorder.ALL_RECIPES:
            with self.subTest(name=name):
                spec = get_pip_spec(name)
                self.assertTrue(spec.label.strip())
                layer = Sdf.Layer.FindOrOpen(str(SRC / "scenes" / f"{name}.usda"))
                settings = layer.customLayerData["cameraSettings"]["Perspective"]
                main = perspective_view(spec, settings)
                self.assertIsNone(spec.main_view)
                self.assertIsNone(spec.main_focal_length)
                self.assertEqual(main.target, tuple(settings["target"]))
                ray = Gf.Vec3d(*settings["position"]) - Gf.Vec3d(*settings["target"])
                offset = Gf.Vec3d(*main.eye) - Gf.Vec3d(*settings["position"])
                self.assertGreaterEqual(spec.pullback, 0)
                self.assertTrue(Gf.IsClose(offset, ray.GetNormalized() * spec.pullback, 1e-10))
                for view in (spec.view, *(spec.stage_views or {}).values()):
                    self.assertIsNotNone(view)
                    self.assertAlmostEqual(camera_transform(view).GetDeterminant(), 1)
                    self.assertGreater(view.focal_length, 0)
                    detail = Gf.Vec3d(*view.eye) - Gf.Vec3d(*view.target)
                    self.assertLess(
                        Gf.Dot(ray.GetNormalized(), detail.GetNormalized()), cos(radians(25))
                    )

    def test_approved_coffee_view_and_native_framing(self):
        spec = get_pip_spec("coffee_handle_turn")
        self.assertEqual(spec.view, CameraView((0.257, 0.106, 1.219), (0.054, 0.464, 1.052), 20))
        for phase in ("Grasping", "Lowering", "Aligning", "Inserting", "Releasing"):
            self.assertEqual(pip_view(spec, f"Unlock & Relock  /  {phase}"), spec.view)
        for phase in ("Unlocking", "Locking"):
            self.assertEqual(
                pip_view(spec, f"Unlock & Relock  /  {phase}"),
                CameraView((-0.26, 0.39, 1.03), (0.035, 0.548, 1.055), 25),
            )
        self.assertEqual(spec.pullback, 0)
        self.assertEqual(get_pip_spec("lift_carton").pullback, 0)
        self.assertGreater(get_pip_spec("proposal_55_roller_sponge").pullback, 0)


class RecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = cls.enterClassContext(mock_panel())

    def test_inventory_and_cli(self):
        registered = {
            path.stem
            for path in (SRC / "scenes").glob("*.usda")
            if self.panel.has_skills(path.stem)
        }
        self.assertEqual(len(registered), 76 + 25)
        self.assertSetEqual(set(recorder.ALL_RECIPES), registered)
        self.assertSetEqual(set(recorder.TABLETOP), set(self.panel.TABLETOP_TASKS))
        self.assertEqual(recorder.parse_args([]).scenes, list(recorder.RECIPES))
        self.assertEqual(recorder.parse_args([]).pip, "adaptive")
        for mode in ("off", "adaptive", "always"):
            args = recorder.parse_args(["--pip", mode, *sorted(registered)])
            self.assertEqual(args.pip, mode)
            self.assertSetEqual(set(args.scenes), registered)

    def test_added_native_controllers(self):
        for name in self.panel.CONTROLLERS.keys() - recorder.RECIPES.keys():
            with self.subTest(scene=name):
                skills = select(self.panel, name)
                session, indices = simulate(skills)
                with patch.object(self.panel, "Manipulation", return_value=session):
                    metrics = drive(self.panel, skills, recorder.ALL_RECIPES[name])
                expected = (
                    [1] if name == "lift_carton" else list(range(len(skills.controller.actions)))
                )
                self.assertEqual(indices, expected)
                self.assertEqual(metrics["physics_steps"], 48 * len(indices))
                if name in recorder.TABLETOP:
                    self.assertEqual(metrics["result"], {"verified": True})
                    self.assertEqual(metrics["skill_ticks"], 6)

    def test_unverified_tabletop(self):
        name = "proposal_55_roller_sponge"
        skills = select(self.panel, name)
        session, _ = simulate(skills)
        with patch.object(self.panel, "Manipulation", return_value=session):
            drive(self.panel, skills, recorder.ALL_RECIPES[name])
        session.task.result = None
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            recorder.verify_step(skills, session, 0, recorder.TABLETOP[name], {})

    def test_pen_spin_brakes_in_the_same_session(self):
        skills = select(self.panel, "pen_spin")
        session = MagicMock(tick=0)

        def step(drive):
            session.tick += 1
            if drive:
                session.last_motion_tick = session.tick
            return True

        session.step.side_effect = step
        spin = MagicMock(return_value=session)
        with patch.dict(sys.modules, {"revobench.penspin": SimpleNamespace(PenSpin=spin)}):
            metrics = drive(self.panel, skills, recorder.ALL_RECIPES["pen_spin"])
        spin.assert_called_once()
        self.assertEqual(metrics["spin_ticks"], recorder.SPIN_TICKS)
        self.assertEqual(metrics["physics_steps"], (recorder.SPIN_TICKS + 36) * 8)
        self.assertEqual(session.step.call_args_list[-36:], [call(0.0)] * 36)
        self.assertFalse(skills.running)
        self.assertTrue(skills.status.text.endswith("Stopped"))


class OverlayTests(unittest.TestCase):
    def setUp(self):
        # Supply only the Kit services the live overlay uses. Exercise the real
        # USD layer and the same controller that the viewer and recorder share.
        omni = MagicMock()
        self.rep, self.ui = omni.replicator.core, omni.ui
        self.viewport = omni.kit.viewport.utility.get_active_viewport_window.return_value
        modules = {
            "omni": omni,
            "omni.replicator": omni.replicator,
            "omni.replicator.core": self.rep,
            "omni.usd": omni.usd,
            "omni.kit.viewport.utility": omni.kit.viewport.utility,
            "isaacsim.core.utils.viewports": MagicMock(),
            "revobench.motion": MagicMock(),
            "revobench.skills": MagicMock(),
            "revobench.tactile": MagicMock(),
        }
        self.enterContext(patch.dict(sys.modules, modules))
        spec = importlib.util.spec_from_file_location("revobench.viewer", SRC / "viewer.py")
        self.viewer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.viewer)
        stage = Usd.Stage.CreateInMemory()
        lens = Sdf.Layer.CreateAnonymous("cameras")
        stage.GetSessionLayer().subLayerPaths = [lens.identifier]
        self.pip = self.viewer.PipController()
        self.pip.button = SimpleNamespace(checked=False)
        self.pip.select(stage, lens, "coffee_handle_turn")
        self.skills = SimpleNamespace(running=False)
        # Kit supplies these RTX attributes on the session RenderProduct.
        product = self.rep.create.render_product.return_value
        product.path = "/Render/PiP"
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            self.prim = stage.DefinePrim(product.path, "RenderProduct")
            for name, kind in (
                ("post:aa:op", Sdf.ValueTypeNames.Token),
                ("newDenoiser:enabled", Sdf.ValueTypeNames.Bool),
                ("post:motionblur:enabled", Sdf.ValueTypeNames.Bool),
                ("directLighting:sampledLighting:denoisingTechnique", Sdf.ValueTypeNames.Token),
                ("directLighting:domeLight:denoisingTechnique", Sdf.ValueTypeNames.Token),
                ("rt:directLighting:samples", Sdf.ValueTypeNames.UInt),
                ("rt:indirectdiffuse:enabled", Sdf.ValueTypeNames.Bool),
                ("rt:reflections:enabled", Sdf.ValueTypeNames.Bool),
                ("shadows:enabled", Sdf.ValueTypeNames.Bool),
            ):
                self.prim.CreateAttribute("omni:rtx:" + name, kind)

    def test_spatial_render_settings_are_private_to_the_inset(self):
        self.pip.create()
        self.assertFalse(self.pip.stage.GetRootLayer().dirty)
        for name, expected in (
            ("post:aa:op", "fxaa"),
            ("newDenoiser:enabled", False),
            ("post:motionblur:enabled", False),
            ("directLighting:sampledLighting:denoisingTechnique", "None"),
            ("shadows:enabled", False),
        ):
            attr = self.prim.GetAttribute("omni:rtx:" + name)
            self.assertEqual(attr.Get(), expected)
            self.assertEqual(attr.GetPropertyStack()[0].layer, self.pip.stage.GetSessionLayer())

    def test_missing_render_setting_does_not_silently_reenable_history(self):
        with Usd.EditContext(self.pip.stage, self.pip.stage.GetSessionLayer()):
            self.prim.RemoveProperty("omni:rtx:post:aa:op")
        with self.assertRaisesRegex(RuntimeError, "post:aa:op"):
            self.pip.create()
        self.rep.create.render_product.return_value.destroy.assert_called_once()

    def test_publish_does_not_blend_the_previous_pose(self):
        pip = self.pip
        pip.create()
        pip.active = True
        pip.frame.computed_width, pip.frame.computed_height = 1050, 820
        desk = np.full((480, 768, 4), [188, 191, 194, 255], dtype=np.uint8)
        moving = desk.copy()
        moving[:200, :100, :3] = 60
        pip.rgb.get_data.side_effect = [moving, desk]
        for expected in (moving, desk):
            self.assertTrue(pip.publish())
            published = self.viewer.publish.call_args.args[1]
            self.assertIs(published, pip.rgba)
            np.testing.assert_array_equal(published, expected[::2, ::2])
        self.assertEqual(pip.frame.invalidate_raster.call_count, 2)

    def test_manual_toggle_and_cleanup(self):
        pip = self.pip
        pip.create()
        pip.inset.visible = self.ui.ZStack.call_args.kwargs["visible"]
        self.rep.create.render_product.assert_called_once_with(
            PIP_CAMERA, (768, 480), render_vars=["LdrColor"]
        )
        self.viewport.get_frame.assert_called_once_with("revobench.pip")
        pip.frame.computed_width, pip.frame.computed_height = 1050, 820
        frame, product, rgb = pip.frame, pip.product, pip.rgb
        rgb.attach.assert_called_once_with(product.path)
        updates = product.hydra_texture.set_updates_enabled
        pip.update(self.skills)
        self.assertFalse(frame.visible)
        rgb.get_data.assert_not_called()
        pip.toggle()
        rgb.get_data.return_value = SimpleNamespace(size=0)
        pip.update(self.skills)
        self.assertFalse(pip.inset.visible)
        pixels = np.full((480, 768, 4), 255, dtype=np.uint8)
        pixels[::2, ::2, :3] = 3
        rgb.get_data.return_value = pixels
        pip.update(self.skills)
        self.assertTrue(frame.visible and pip.button.checked)
        self.viewer.publish.assert_called_once()
        image, rgba = self.viewer.publish.call_args.args
        self.assertIs(image, pip.image)
        self.assertEqual(rgba.shape, (240, 384, 4))
        self.assertTrue(np.all(rgba == [192, 192, 192, 255]))
        self.ui.Pixel.assert_any_call(294)
        pip.toggle()
        pip.update(self.skills)
        self.assertEqual(rgb.get_data.call_count, 2)
        self.assertFalse(frame.visible or pip.button.checked)
        self.assertEqual(updates.call_args_list[-2:], [call(True), call(False)])
        pip.close()
        frame.clear.assert_called_once()
        rgb.detach.assert_called_once()
        product.destroy.assert_called_once()
        self.rep.orchestrator.step.assert_not_called()

    def test_capture_waits_for_rgb_without_a_skill_tick(self):
        capture = recorder.Capture.__new__(recorder.Capture)
        capture.app = MagicMock()
        capture.render_waits = []
        capture.pip = SimpleNamespace(
            active=True, view_changed=False, publish=MagicMock(side_effect=[False, True, True])
        )
        viewport = MagicMock()

        def subscribe(callback):
            capture.app.update.side_effect = lambda: callback(viewport)

        viewport.subscribe_to_frame_change.side_effect = subscribe
        capture.wait_for_viewport(viewport)
        self.assertEqual(capture.render_waits, [11])
        capture.pip.active = False
        capture.wait_for_viewport(viewport)
        self.assertEqual(capture.render_waits, [11, 5])
        capture.pip.active = capture.pip.view_changed = True
        capture.wait_for_viewport(viewport)
        self.assertEqual(capture.render_waits, [11, 5, 12])
        self.assertEqual(capture.pip.publish.call_count, 3)
        self.rep.orchestrator.step.assert_not_called()

    def test_phase_switch_only_changes_the_inset_camera(self):
        pip = self.pip
        pip.select(pip.stage, pip.layer, "assembly_bench")
        pip.mode, pip.enabled = "adaptive", True
        pip.create()
        main = UsdGeom.Camera.Define(pip.stage, "/OmniverseKit_Persp")
        main.MakeMatrixXform().Set(Gf.Matrix4d(1))
        initial = recorder.camera_state(pip.stage, "/OmniverseKit_Persp")
        self.skills.running = True
        for status in ("Thread Nut  /  Align", "Mesh gear  /  Seat", "Insert Plug", "Ready"):
            with self.subTest(status=status):
                self.skills.status = SimpleNamespace(text=status)
                pip.update(self.skills)
                self.assertTrue(pip.view_changed)
                pip.update(self.skills)
                self.assertFalse(pip.view_changed)
                expected = (
                    pip.spec.view
                    if status == "Ready"
                    else next(
                        view
                        for key, view in pip.spec.stage_views.items()
                        if status.lower().startswith(key.lower())
                    )
                )
                cam = UsdGeom.Camera.Get(pip.stage, PIP_CAMERA)
                self.assertEqual(cam.GetLocalTransformation(), camera_transform(expected))
                self.assertEqual(cam.GetFocalLengthAttr().Get(), expected.focal_length)
                self.assertEqual(recorder.camera_state(pip.stage, "/OmniverseKit_Persp"), initial)
        self.rep.create.render_product.assert_called_once()
        self.rep.orchestrator.step.assert_not_called()

    def test_capture_rejects_missing_pip_before_publishing(self):
        capture = recorder.Capture.__new__(recorder.Capture)
        capture.writer = None
        capture.name = "coffee_handle_turn"
        capture.render_waits = [5] * 10
        capture.pip = self.pip
        self.pip.enabled = True
        for mode, ranges in (("adaptive", []), ("always", [[2, 10]])):
            with self.subTest(mode=mode):
                self.pip.mode = mode
                capture.metrics = {"pip": {"frame_ranges": ranges}}
                with self.assertRaisesRegex(RuntimeError, f"missing {mode} PiP"):
                    capture.finish(self.skills)

    def test_adaptive_feed_keeps_rtx_buffer_warm_between_phases(self):
        pip = self.pip
        pip.mode, pip.enabled = "adaptive", True
        pip.create()
        updates = pip.product.hydra_texture.set_updates_enabled
        self.skills.status = SimpleNamespace(text="Unlock & Relock  /  Unlocking")
        for running, label in (
            (False, "Ready"),
            (True, "Grasping"),
            (True, "Inserting"),
            (True, "Checking lock"),
            (False, "Ready"),
        ):
            self.skills.running = running
            self.skills.status.text = f"Unlock & Relock  /  {label}"
            pip.update(self.skills)
        # Never toggle Hydra updates mid-clip in adaptive mode (avoids RTX GI/exposure flash).
        updates.assert_not_called()
        self.assertFalse(pip.frame.visible)
        self.rep.orchestrator.step.assert_not_called()


if __name__ == "__main__":
    unittest.main()
