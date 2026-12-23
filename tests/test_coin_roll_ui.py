"""Exercise the viewer's Skills controls without starting Kit or a simulator."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


class CoinRollUI(unittest.TestCase):
    def setUp(self):
        # Stub the Isaac-dependent controllers. Load the real panel in isolation.
        modules = {
            f"revobench.{name}": MagicMock()
            for name in (
                "appliances",
                "bakery_tongs",
                "bucket",
                "bun_weighing",
                "burr",
                "carton",
                "charger",
                "coffee",
                "coin_roll",
                "cube_reorient",
                "cup",
                "desk_books",
                "desk_cup",
                "desk_drawer",
                "desk_glasses",
                "desk_organization",
                "desk_pens",
                "desk_tidy",
                "desktop",
                "dice",
                "fasten_screw",
                "folder_store_pen",
                "fridge_drinks",
                "fruit_basket",
                "glasses",
                "hammer",
                "insert_pen",
                "insertion",
                "jenga",
                "kitchen",
                "knob",
                "labyrinth",
                "lens_swap",
                "make_burger",
                "marker_capping",
                "open_book",
                "open_fridge",
                "oven",
                "physics",
                "pipette",
                "power_drill",
                "stack",
                "turntable",
                "typing_task",
            )
        }
        self.coin = modules["revobench.coin_roll"].CoinRoll
        ui = MagicMock()
        ui.Button.side_effect = lambda title, **kw: SimpleNamespace(text=title, **kw)
        modules["omni"] = SimpleNamespace(ui=ui)
        self.enterContext(patch.dict(sys.modules, modules))
        path = Path(__file__).resolve().parents[1] / "src/revobench/skills.py"
        spec = importlib.util.spec_from_file_location("revobench.skills", path)
        panel = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(panel)
        self.clock = panel.monotonic = MagicMock(return_value=0.0)
        self.skills = panel.Skills(MagicMock(), MagicMock(), MagicMock(), MagicMock())
        self.skills.select("coin_roll")
        self.assertEqual(ui.ComboBox.call_args.args, (1, "Left Hand", "Right Hand"))
        self.assertEqual(ui.ComboBox.call_args.kwargs["identifier"], "coin_hand")
        self.assertEqual(
            {key: button.identifier for key, button in self.skills.buttons.items()},
            {
                "left": "skill_roll_left",
                "right": "skill_roll_right",
                "toss_left_to_right": "skill_toss_left_to_right",
                "toss_right_to_left": "skill_toss_right_to_left",
            },
        )

        self.assertEqual(self.skills.buttons["toss_left_to_right"].text, "Toss to R")
        self.assertEqual(self.skills.buttons["toss_right_to_left"].text, "Toss to L")

    def session(self, *steps):
        session = self.coin.return_value = MagicMock(toss=False, can_return=False)
        session.step.side_effect = steps
        session.start_toss.side_effect = lambda: setattr(session, "toss", True)
        return session

    def tick(self):
        self.clock.return_value += 1 / 60
        self.assertTrue(self.skills.update())

    def test_four_rolls_pause_and_resume_on_the_same_finger(self):
        skills = self.skills
        hand = skills.inputs[0].model.get_item_value_model()
        for i, (source, target) in enumerate((("left", "right"), ("right", "left"))):
            toss = skills.buttons[f"toss_{source}_to_{target}"]
            wrong = skills.buttons[f"toss_{target}_to_{source}"]
            for direction in ("left", "right"):
                with self.subTest(source=source, direction=direction):
                    hand.as_int = i
                    session = self.session(False, True, False, True)
                    skills.buttons[direction].clicked_fn()
                    self.coin.assert_called_with(skills.stage, skills.edits, source, direction)
                    self.assertTrue(skills.update())
                    self.assertFalse(skills.update())
                    self.tick()
                    self.assertFalse(skills.running)
                    self.assertIs(skills.session, session)
                    session.close.assert_not_called()
                    self.assertIn("Roll complete", skills.status.text)
                    self.assertTrue(skills.inputs[0].enabled)
                    self.assertTrue(toss.enabled)
                    self.assertFalse(wrong.enabled)

                    # Changing the next roll's hand cannot move the currently held coin.
                    hand.as_int = 1 - i
                    wrong.clicked_fn()
                    self.clock.return_value += 20
                    self.assertFalse(skills.update())
                    session.start_toss.assert_not_called()
                    toss.clicked_fn()
                    self.assertIs(skills.session, session)
                    session.start_toss.assert_called_once_with()
                    self.assertTrue(skills.update())
                    self.assertEqual(session.step.call_count, 3)
                    self.assertFalse(skills.update())
                    self.tick()
                    session.close.assert_called_once()
                    self.assertIsNone(skills.session)
                    self.assertIn(f"{target.title()} hand caught", skills.status.text)
                    self.assertTrue(all(b.enabled and not b.checked for b in skills.buttons.values()))
        self.assertEqual(self.coin.call_count, 4)
        self.assertEqual(skills.edits.Clear.call_count, 4)
        self.assertEqual(skills.touch.select.call_count, 4)
        skills.touch.select.assert_called_with("coin")

    def test_toss_from_ready_runs_little_to_index_then_toss(self):
        skills = self.skills
        for source, target in (("left", "right"), ("right", "left")):
            with self.subTest(source=source, target=target):
                skills.inputs[0].model.get_item_value_model().as_int = int(target == "right")
                session = self.session(True, True)
                button = skills.buttons[f"toss_{source}_to_{target}"]
                button.clicked_fn()
                self.coin.assert_called_with(skills.stage, skills.edits, source, source)
                self.assertIn("queued", skills.status.text)
                self.assertTrue(button.checked)
                self.assertFalse(skills.inputs[0].enabled)
                self.assertFalse(any(b.enabled for b in skills.buttons.values()))
                session.start_toss.assert_not_called()
                self.assertTrue(skills.update())
                session.start_toss.assert_called_once_with()
                self.assertIn("Tossing", skills.status.text)
                self.assertFalse(any(b.enabled for b in skills.buttons.values()))
                self.tick()
                self.assertIn("Toss complete", skills.status.text)
                session.close.assert_called_once()
        self.assertEqual(self.coin.call_count, 2)
        self.assertEqual(skills.edits.Clear.call_count, 2)
        self.assertEqual(skills.refresh.call_count, 2)

    def catch_for_return(self, source, target):
        skills = self.skills
        session = self.session(True, True, True, True)
        session.direction = source

        def start_return():
            session.toss = session.can_return = False

        session.start_return.side_effect = start_return
        skills.buttons[f"toss_{source}_to_{target}"].clicked_fn()
        self.assertTrue(skills.update())
        session.can_return = True
        self.tick()
        self.assertFalse(skills.running)
        self.assertIs(skills.session, session)
        self.assertTrue(skills.status.text.startswith("Toss complete"))
        self.assertIn(f"Toss to {source[0].upper()} to return", skills.status.text)
        self.assertTrue(skills.inputs[0].enabled)
        self.assertTrue(all(b.enabled and not b.checked for b in skills.buttons.values()))
        session.close.assert_not_called()
        return session

    def test_return_roll_and_toss_keep_the_same_session_until_the_second_catch(self):
        skills = self.skills
        for source, target in (("left", "right"), ("right", "left")):
            with self.subTest(source=source):
                session = self.catch_for_return(source, target)
                self.clock.return_value += 20
                self.assertFalse(skills.update())
                back = skills.buttons[f"toss_{target}_to_{source}"]
                back.clicked_fn()
                back.clicked_fn()
                session.start_return.assert_called_once_with()
                self.assertIs(skills.session, session)
                self.assertTrue(skills.running and skills.toss_queued)
                self.assertTrue(skills.buttons[source].checked and back.checked)
                self.assertFalse(any(b.enabled for b in skills.buttons.values()))
                self.assertIn(f"{target.title()} hand  ·  Rolling {source}", skills.status.text)
                self.assertTrue(skills.update())
                self.assertFalse(skills.update())
                self.assertEqual(session.step.call_count, 3)
                self.assertEqual(session.start_toss.call_count, 2)
                self.assertIn(f"Tossing to the {source} hand", skills.status.text)
                self.tick()
                self.assertIn(f"{source.title()} hand caught", skills.status.text)
                session.close.assert_called_once()
                self.assertIsNone(skills.session)
                self.assertTrue(all(b.enabled for b in skills.buttons.values()))
        self.assertEqual(self.coin.call_count, 2)
        self.assertEqual(skills.edits.Clear.call_count, 2)
        self.assertEqual(skills.touch.select.call_count, 2)

    def test_fresh_roll_or_repeat_toss_discards_the_optional_return(self):
        skills = self.skills
        for key in ("left", "right", "toss_right_to_left"):
            with self.subTest(key=key):
                first = self.catch_for_return("right", "left")
                skills.inputs[0].model.get_item_value_model().as_int = 0
                second = self.session(True)
                skills.buttons[key].clicked_fn()
                first.start_return.assert_not_called()
                first.close.assert_called_once()
                self.assertIs(skills.session, second)
                self.assertTrue(skills.running)
                self.assertEqual(skills.toss_queued, key == "toss_right_to_left")
                skills.close()

    def test_return_error_closes_the_retained_session(self):
        skills = self.skills
        session = self.catch_for_return("left", "right")
        session.start_return.side_effect = OSError("Missing return plan")
        skills.buttons["toss_right_to_left"].clicked_fn()
        session.close.assert_called_once()
        self.assertIn("Missing return plan", skills.status.text)
        self.assertFalse(skills.running or skills.toss_queued)
        self.assertFalse(any(b.enabled for b in skills.buttons.values()))

    def test_queue_once_during_any_roll(self):
        skills = self.skills
        for i, (source, target) in enumerate((("left", "right"), ("right", "left"))):
            key = f"toss_{source}_to_{target}"
            skills.inputs[0].model.get_item_value_model().as_int = i
            for direction in ("left", "right"):
                with self.subTest(source=source, direction=direction):
                    session = self.session(False, True, True)
                    skills.buttons[direction].clicked_fn()
                    self.assertTrue(skills.update())
                    self.assertEqual([k for k, b in skills.buttons.items() if b.enabled], [key])
                    skills.buttons[f"toss_{target}_to_{source}"].clicked_fn()
                    self.assertFalse(skills.toss_queued)
                    skills.buttons[key].clicked_fn()
                    self.assertFalse(any(b.enabled for b in skills.buttons.values()))
                    skills.buttons[key].clicked_fn()
                    session.start_toss.assert_not_called()
                    self.tick()
                    session.start_toss.assert_called_once_with()
                    self.assertFalse(skills.toss_queued)
                    self.assertTrue(skills.buttons[key].checked)
                    skills.buttons[direction].clicked_fn()
                    self.tick()
                    session.close.assert_called_once()
        self.assertEqual(self.coin.call_count, 4)
        self.assertEqual(skills.edits.Clear.call_count, 4)

    def test_restart_closes_paused_stage_before_creating_a_new_one(self):
        skills = self.skills
        skills.inputs[0].model.get_item_value_model().as_int = 0
        first = self.session(True)
        skills.buttons["right"].clicked_fn()
        self.assertTrue(skills.update())
        second = self.session(True)

        def restart(*args):
            first.close.assert_called_once()
            return second

        self.coin.side_effect = restart
        skills.buttons["left"].clicked_fn()
        self.assertIs(skills.session, second)
        self.assertEqual(skills.edits.Clear.call_count, 2)
        self.assertFalse(skills.toss_queued)

    def test_reset_takeover_and_scene_switch_discard_queued_or_paused_roll(self):
        skills = self.skills
        for queued in (True, False):
            for action in ("left", "right", "reset", "switch"):
                with self.subTest(queued=queued, action=action):
                    skills.select("coin_roll")
                    skills.inputs[0].model.get_item_value_model().as_int = 1
                    session = self.session(True)
                    skills.buttons["right"].clicked_fn()
                    if queued:
                        skills.buttons["toss_right_to_left"].clicked_fn()
                    else:
                        self.assertTrue(skills.update())
                    if action == "switch":
                        skills.select("pen_spin")
                    elif action == "reset":
                        skills.close()
                    else:
                        skills.takeover(action)
                    session.close.assert_called_once()
                    self.assertFalse(skills.running)
                    self.assertIsNone(skills.session)
                    self.assertFalse(skills.toss_queued)
                    self.assertFalse(skills.update())
                    session.start_toss.assert_not_called()

    def test_toss_start_error_or_missed_catch_requires_reset(self):
        skills = self.skills
        for fail_at_start in (True, False):
            session = self.session(True, RuntimeError("Missed catch"))
            if fail_at_start:
                session.start_toss.side_effect = OSError("Missing plan")
            skills.buttons["toss_left_to_right"].clicked_fn()
            self.assertTrue(skills.update())
            if not fail_at_start:
                self.tick()
            self.assertIn("Missing plan" if fail_at_start else "Missed catch", skills.status.text)
            session.close.assert_called_once()
            self.assertFalse(skills.toss_queued)
            self.assertFalse(any(b.enabled for b in skills.buttons.values()))
            skills.close()
            self.assertTrue(all(b.enabled for b in skills.buttons.values()))

    def test_coin_loss_stops_skill(self):
        skills = self.skills
        skills.inputs[0].model.get_item_value_model().as_int = 0
        session = self.coin.return_value
        session.step.side_effect = RuntimeError("Coin lost")
        skills.buttons["right"].clicked_fn()
        skills.update()
        session.close.assert_called_once()
        self.assertFalse(skills.running)
        self.assertIn("Coin lost", skills.status.text)
        self.assertFalse(any(b.enabled for b in skills.buttons.values()))
        skills.close()
        self.assertTrue(all(b.enabled for b in skills.buttons.values()))

    def test_reset_after_error(self):
        skills = self.skills
        skills.inputs[0].model.get_item_value_model().as_int = 1
        self.coin.side_effect = ValueError("Invalid coin position")
        skills.buttons["left"].clicked_fn()
        self.assertFalse(skills.running)
        self.assertIn("Invalid coin position", skills.status.text)
        self.assertFalse(any(b.enabled for b in skills.buttons.values()))
        skills.close()
        self.assertTrue(all(b.enabled for b in skills.buttons.values()))
