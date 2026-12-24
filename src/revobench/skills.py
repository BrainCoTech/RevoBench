"""Native Skills buttons and scheduling for the selected action."""

from functools import partial
from time import monotonic

from omni import ui

from .appliances import Kettle, Pot, Stapler
from .assembly_bench import AssemblyBench
from .bakery_tongs import BakeryTongs
from .bucket import Bucket
from .bun_weighing import BunWeighing
from .burr import Burr
from .carton import Carton
from .charger import Charger
from .coffee import Coffee
from .cube_reorient import SingleCube, checkpoint
from .cup import Cup
from .desk_books import DeskBooks
from .desk_cup import DeskCup
from .desk_drawer import DeskDrawer
from .desk_glasses import DeskGlasses
from .desk_organization import DeskOrganization
from .desk_pens import DeskPens
from .desk_tidy import DeskTidy
from .desktop import Desktop
from .dice import Dice
from .fasten_screw import FastenScrew
from .folder_store_pen import FolderStorePen
from .fridge_drinks import FridgeDrinks
from .fruit_basket import FruitBasket
from .glasses import Glasses
from .hammer import Hammer
from .insert_pen import InsertPen
from .insertion import InsertPeg, InsertPipette
from .jenga import Jenga
from .kitchen import Kitchen
from .knob import Knob
from .labyrinth import Labyrinth
from .lens_swap import LensSwap
from .make_burger import Burger
from .marker_capping import MarkerCapping
from .open_book import OpenBook
from .open_fridge import OpenFridge
from .oven import Oven
from .physics import Manipulation
from .pipette import Pipette
from .power_drill import PowerDrill
from .precision_weighing import PrecisionWeighing
from .stack import Stack
from .turntable import Turntable
from .typing_task import Typing

CONTINUOUS_TOSSES = 6
WEIGHING = (BunWeighing, PrecisionWeighing)

DESK_TASKS = {
    "desk_books": DeskBooks,
    "desk_cup": DeskCup,
    "desk_drawer": DeskDrawer,
    "desk_glasses": DeskGlasses,
    "desk_organization": DeskOrganization,
    "desk_pens": DeskPens,
}

CONTROLLERS = {
    **DESK_TASKS,
    "assembly_bench": AssemblyBench,
    "bakery_tongs": BakeryTongs,
    "bun_weighing": BunWeighing,
    "carry_dutch_oven": Oven,
    "coffee_handle_turn": Coffee,
    "cube_reorient": SingleCube,
    "cup_hang": Cup,
    "dj_turntable": Turntable,
    "double_dice_reorient": Dice,
    "fasten_screw": FastenScrew,
    "fold_glasses": Glasses,
    "folder_store_pen": FolderStorePen,
    "fridge_drinks": FridgeDrinks,
    "fruit_basket": FruitBasket,
    "hammer": Hammer,
    "insert_peg": InsertPeg,
    "insert_pen": InsertPen,
    "insert_pipette": InsertPipette,
    "install_dimm_power_on": Desktop,
    "kitchen": Kitchen,
    "lift_bucket": Bucket,
    "lift_carton": Carton,
    "lift_kettle_lid": Kettle,
    "lift_pot_lid": Pot,
    "make_burger": Burger,
    "marker_capping": MarkerCapping,
    "open_book": OpenBook,
    "open_fridge": OpenFridge,
    "open_stapler": Stapler,
    "plug_charger": Charger,
    "power_drill": PowerDrill,
    "precision_weighing": PrecisionWeighing,
    "pull_jenga_block": Jenga,
    "real2sim_desk_tidy": DeskTidy,
    "rotate_knob": Knob,
    "solve_burr_puzzle": Burr,
    "sop_lab_pipetting": Pipette,
    "stack_blocks": Stack,
    "swap_dslr_lens": LensSwap,
    "type_text": Typing,
    "wooden_labyrinth": Labyrinth,
}


def has_skills(scene):
    return scene in CONTROLLERS or scene in ("beanbag_toss", "coin_roll", "pen_spin")


class Skills:
    def __init__(self, stage, edits, touch, refresh):
        self.stage, self.edits, self.touch = stage, edits, touch
        self.refresh = refresh
        self.session = None
        self.buttons = {}
        self.run_all = None
        self.scene = ""
        ui.Label("Skills", name="title", height=26)
        self.frame = ui.Frame()

    def select(self, scene):
        self.close()
        self.scene = scene
        self.controller = CONTROLLERS.get(scene)
        self.frame.clear()
        self.run_all = None
        self.buttons = {}
        self.inputs = []
        with self.frame:
            if not has_skills(scene):
                ui.Label("None", identifier="no_skills")
                return
            actions = self.controller.actions if self.controller else ()
            # Longer sequences need two rows to keep every step clickable on a small display.
            two_rows = len(actions) > 4
            self.frame.height = ui.Pixel(92 if two_rows else 58)
            with ui.VStack(spacing=3):
                with ui.HStack(height=26 if scene == "coin_roll" else 20, spacing=5):
                    self.status = ui.Label("", identifier="skill_status", elided_text=True)
                    if scene in DESK_TASKS or self.controller is Burger:
                        self.run_all = ui.Button(
                            "Run All",
                            name="skill",
                            width=82,
                            identifier="skill_run_all",
                            clicked_fn=self.run_remaining,
                        )
                    elif scene == "beanbag_toss":
                        for hand in ("left", "right"):
                            self._beanbag_button(
                                f"pickup_{hand}",
                                f"Pick Up {hand[0].upper()}",
                                width=74,
                                tooltip=f"Start on the table and pick up with the {hand} hand",
                            )
                    elif scene == "coin_roll":
                        self.inputs.append(
                            ui.ComboBox(
                                1,
                                "Left Hand",
                                "Right Hand",
                                identifier="coin_hand",
                                width=118,
                                tooltip="Hand for Roll Left and Roll Right",
                            )
                        )
                with (
                    ui.VGrid(column_count=3, row_height=32, spacing=5)
                    if two_rows
                    else ui.HStack(spacing=5)
                ):
                    if self.controller is Typing:
                        self.inputs.append(
                            ui.StringField(
                                identifier="type_text", width=ui.Fraction(3), tooltip="Text to type"
                            )
                        )
                    elif self.controller in WEIGHING:
                        ui.Label("Target (g)", width=72)
                        field = ui.StringField(
                            identifier="target_grams",
                            tooltip=f"{self.controller.hint}. Execute starts with an empty scale.",
                        )
                        field.model.set_value(str(self.controller.grams))
                        self.inputs.append(field)
                    elif self.controller is SingleCube:
                        self.inputs.append(
                            ui.ComboBox(
                                0,
                                "Examples",
                                "Random 3",
                                "Random 6",
                                identifier="cube_scramble",
                                tooltip="Tested starts or random quarter turns",
                            )
                        )
                    elif self.controller is Dice:
                        for side, face in zip(("Left", "Right"), Dice.faces):
                            ui.Label(side, width=38)
                            self.inputs.append(
                                ui.ComboBox(
                                    face - 1,
                                    *"123456",
                                    identifier="face_" + side.lower(),
                                    tooltip=f"{side} die · top face",
                                )
                            )
                    if self.controller:
                        for i, title in enumerate(actions):
                            weight = max(1, len(title) / 9) if 3 <= len(actions) <= 4 else 1
                            self.buttons[i] = ui.Button(
                                title,
                                name="skill",
                                width=ui.Fraction(weight),
                                identifier="skill_" + title.lower().replace(" ", "_"),
                                clicked_fn=partial(self.start, i),
                            )
                        if self.controller is BunWeighing:
                            self.inputs[0].width = ui.Fraction(0.65)
                            self.buttons[2].width = ui.Fraction(1.35)
                            self.buttons[0].tooltip = "Start a fresh batch at the target weight"
                            self.buttons[1].tooltip = "Move one bun from the plate to the scale"
                            self.buttons[2].tooltip = "Return the last bun to the plate"
                    elif scene == "beanbag_toss":
                        self._beanbag_button("left_to_right", "Left → Right")
                        self._beanbag_button("right_to_left", "Right → Left")
                        self._beanbag_button(
                            "continuous",
                            "Continuous Toss",
                            width=ui.Fraction(1.36),
                            tooltip=f"Alternate for {CONTINUOUS_TOSSES} catches from the holding hand "
                            "or start on the right",
                        )
                    elif scene == "coin_roll":
                        for direction in ("left", "right"):
                            self.buttons[direction] = ui.Button(
                                "Roll " + direction.title(),
                                name="skill",
                                identifier="skill_roll_" + direction,
                                clicked_fn=partial(self.roll, direction),
                                tooltip=f"Roll toward the {direction} of the default view",
                            )
                        for source, target in (("left", "right"), ("right", "left")):
                            key = f"toss_{source}_to_{target}"
                            self.buttons[key] = ui.Button(
                                f"Toss to {target[0].upper()}",
                                name="skill",
                                identifier="skill_" + key,
                                width=ui.Fraction(1.16),
                                clicked_fn=partial(self.toss, key, source),
                                tooltip=f"Roll on the {source} hand, then toss to the {target} hand",
                            )
                    else:
                        for key, title, hint in (
                            (
                                "start",
                                "Grasp & Start",
                                "Reset to the open cradle and start spinning",
                            ),
                            ("forward", "Forward", "Spin forward in the right hand"),
                            ("reverse", "Reverse", "Reverse the spin in the right hand"),
                            ("stop", "Stop", "Brake and hold the pen"),
                        ):
                            self.buttons[key] = ui.Button(
                                title,
                                name="stop" if key == "stop" else "skill",
                                identifier="skill_" + key,
                                width=ui.Fraction(1.55 if key == "start" else 1),
                                clicked_fn=partial(self.spin, key),
                                tooltip=hint,
                            )
        self.ready()

    def ready(self):
        self.status.text = "Pen Spinning" if self.scene == "pen_spin" else "Ready"
        if self.controller is Typing:
            self.status.text = "Enter text, then click Type"
        elif self.controller in WEIGHING:
            self.status.text = self.controller.hint
        elif self.controller is Dice:
            self.status.text = "Choose the top face for each die"
        elif self.controller is SingleCube:
            self.status.text = "Right hand  ·  Scramble to begin"
        elif self.scene == "beanbag_toss":
            self.status.text = "Choose a toss or pick up"
        elif self.scene == "coin_roll":
            self.status.text = "Choose a hand to roll, or toss after a roll"
        if self.run_all is not None:
            self.run_all.enabled = True
            self.run_all.text = "Run All"
        self.status.tooltip = ""
        for widget in self.inputs:
            widget.enabled = True
        for key, button in self.buttons.items():
            button.checked = False
            if self.controller:
                button.name = "skill"
            button.enabled = self.controller in (None, Carton) or key == 0
        if self.controller is AssemblyBench:
            self.touch.combo.enabled = True
            completed = self.session.task.completed if self.session is not None else ()
            for key, button in self.buttons.items():
                button.enabled = key not in completed
        elif self.controller is BunWeighing:
            count = self.session.task.count if self.session is not None else 0
            self.buttons[1].enabled = count < BunWeighing.capacity
            self.buttons[2].enabled = count > 0

    def close(self, message=None):
        if self.session is not None:
            self.session.close()
            self.session = None
        self.sequence = None
        self.chaining = False
        self.running = False
        self.toss_queued = False
        self.beanbag_catches = None
        self.idle = None
        self.drive = 0.0
        self.index = 0
        if self.buttons:
            self.ready()
            if message:
                self.status.text = message

    def run_remaining(self):
        if self.run_all.enabled and not self.running:
            self.chaining = True
            self.start(self.index)

    def start(self, index):
        if self.controller is SingleCube and index == 0:
            self.close()
        if self.running or not self.buttons[index].enabled:
            return
        if self.controller is Typing and not self.inputs[0].model.as_string:
            self.status.text = "Enter text first"
            return
        new_batch = self.controller in WEIGHING and index == 0
        if new_batch:
            try:
                grams = self.controller.parse_grams(self.inputs[0].model.as_string)
            except ValueError as exc:
                self.status.text = str(exc)
                return
        try:
            if new_batch and self.session is not None:
                self.close()
            if self.session is None:
                if self.controller is not Carton:
                    self.edits.Clear()
                self.session = Manipulation(self.stage, self.edits, self.scene, self.controller)
            task = self.session.task
            if self.controller is Carton and index == 0:
                task.refresh(self.session)
                self.buttons[1].enabled = True
                x, y, _ = task.goal()
                self.status.text = f"Target   X {x * 1000:+.0f}   Y {y * 1000:.0f} mm   Yaw {task.heading.Get():+.1f}°"
                self.refresh()
                return
            self.index = index
            if self.run_all is not None:
                self.run_all.enabled = False
            if self.controller is SingleCube and index == 0:
                mode = self.inputs[0].model.get_item_value_model().as_int
                task.depth = (0, 3, 6)[mode]
            elif self.controller is Typing:
                task.text = self.inputs[0].model.as_string
            elif new_batch:
                task.grams = grams
            elif self.controller is Dice:
                task.faces = tuple(
                    field.model.get_item_value_model().as_int + 1 for field in self.inputs
                )
            for widget in self.inputs:
                widget.enabled = False
            self.last_target = None
            self.sync_target()
            if self.controller is AssemblyBench:
                # The control loop reads this MT target even with the tactile panel hidden.
                self.touch.combo.enabled = False
                task.sensor = self.touch.bind(reset=True)
            self.sequence = task.run(self.session, index)
            self.running = True
            self.next_tick = monotonic()
            for key, button in self.buttons.items():
                button.checked = key == index
                button.name = "running" if key == index else "skill"
                button.enabled = self.controller is SingleCube and key == 0 and index == 1
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.error(exc)

    def sync_target(self):
        # Follow changes of key or block, preserving manual selection between changes.
        task = self.session.task
        target = task.targets[self.index] if hasattr(task, "targets") else task.target
        if target != self.last_target:
            self.touch.select(target)
            self.last_target = target

    def advance(self):
        label = next(self.sequence, None)
        title = self.buttons[self.index].text
        if label is not None:
            self.sync_target()
            self.status.text = f"{title}  /  {label}"
            return
        self.buttons[self.index].checked = False
        self.buttons[self.index].name = "skill"
        self.running = False
        self.sequence = None
        if self.controller is AssemblyBench:
            completed = self.session.task.completed
            if self.index not in completed:
                raise RuntimeError(f"{title} did not pass assembly checks")
            self.ready()
            if len(completed) == len(self.buttons):
                self.index = len(self.buttons)
                self.status.text = "Assembly complete  ·  Reset to repeat"
            else:
                self.status.text = f"{title} complete  ·  {len(completed)} of {len(self.buttons)}"
            return
        if self.controller is BunWeighing:
            # Keep the settled bodies and empty-pan tare for the next single step.
            task = self.session.task
            goal = f" / {task.grams}" if self.index == 0 else ""
            self.index = 0
            self.ready()
            self.status.text = (
                f"{max(0.0, task.result):.1f}{goal} g  ·  Stable  ·  "
                f"{task.count} of {task.capacity} on scale"
            )
            return
        self.index += 1
        if self.controller is PrecisionWeighing:
            task = self.session.task
            self.ready()
            self.status.text = (
                f"{task.result:.1f} / {task.grams} g  ·  Stable  ·  Execute for new batch"
            )
        elif self.controller in (Dice, Typing):
            self.index = 0
            self.ready()
            self.status.text = f"{title} complete"
            if self.controller is Dice:
                left, right = self.session.task.up()
                self.status.text = f"Top faces   ·   Left {left}   Right {right}"
        elif self.controller is SingleCube:
            for widget in self.inputs:
                widget.enabled = True
            self.buttons[0].enabled = True
            self.buttons[1].enabled = self.index == 1
            state = "Scrambled" if self.index == 1 else "Solved"
            self.status.text = f"{state}  ·  Right hand"
            if self.index == 1 and not checkpoint().is_file():
                self.buttons[1].enabled = False
                self.status.text = "Solve needs teacher.pt  ·  See README"
                self.status.tooltip = str(checkpoint())
        elif self.controller is Carton:
            self.index = 0
            self.buttons[0].enabled = True
            self.status.text = "Carton placed  ·  Refresh Target to move again"
        elif self.index < len(self.buttons):
            self.buttons[self.index].enabled = True
            self.status.text = f"{title} complete"
            if self.run_all is not None:
                if self.chaining:
                    self.start(self.index)
                else:
                    self.run_all.text = "Finish All"
                    self.run_all.enabled = True
        else:
            self.chaining = False
            self.status.text = f"{title} complete  ·  Reset to repeat"

    def _beanbag_button(self, key, title, **options):
        self.buttons[key] = ui.Button(
            title,
            name="skill",
            identifier="skill_" + key,
            clicked_fn=partial(self.beanbag, key),
            **options,
        )

    def beanbag(self, skill):
        if self.running or not self.buttons[skill].enabled:
            return
        action = skill
        if skill == "continuous":
            side = self.session.side if self.session is not None else "right"
            action = "left_to_right" if side == "left" else "right_to_left"
        try:
            if self.session is None:
                from .beanbag import Beanbag

                self.edits.Clear()
                self.touch.select("beanbag")
                if skill.startswith("pickup_"):
                    self.session = Beanbag(
                        self.stage, self.edits, "pickup", pickup_hand=skill.removeprefix("pickup_")
                    )
                else:
                    self.session = Beanbag(self.stage, self.edits, action)
            else:
                self.session.resume(action)
            self.refresh()
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.error(exc)
            return
        self.running = True
        self.next_tick = monotonic()
        self.beanbag_catches = 0 if skill == "continuous" else None
        self._beanbag_active(skill)

    def _beanbag_active(self, skill):
        self.status.text = self.buttons[skill].text
        if skill == "continuous":
            self.status.text += f"  ·  {self.beanbag_catches}/{CONTINUOUS_TOSSES}"
        for key, button in self.buttons.items():
            button.checked = key == skill
            button.enabled = False

    def beanbag_tick(self):
        if not self.session.step():
            return
        hand = self.session.side
        if hand not in ("left", "right"):
            raise RuntimeError("Beanbag not held")
        skill = "left_to_right" if hand == "left" else "right_to_left"
        # Chain only verified catches, without pausing or reinitializing the student.
        if self.beanbag_catches is not None:
            self.beanbag_catches += 1
            if self.beanbag_catches < CONTINUOUS_TOSSES:
                self.session.resume(skill)
                self._beanbag_active("continuous")
                return
        self.running = False
        self.status.text = f"{hand.title()} hand  ·  Toss or Reset"
        if self.beanbag_catches is not None:
            self.status.text = f"{self.beanbag_catches} catches  ·  {hand.title()} hand"
        for key, button in self.buttons.items():
            button.checked = False
            button.enabled = key in (skill, "continuous")

    def roll(self, direction, *, hand=None):
        if self.running or not self.buttons[direction].enabled:
            return
        if hand is None:
            hand = ("left", "right")[self.inputs[0].model.get_item_value_model().as_int]
        if self.session is not None:
            self.close()
        try:
            from .coin_roll import CoinRoll

            self.edits.Clear()
            self.session = CoinRoll(self.stage, self.edits, hand, direction)
            self.touch.select("coin")
            self.refresh()
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.error(exc)
            return
        self.begin_roll(hand, direction)

    def begin_roll(self, hand, direction):
        self.toss_target = "right" if hand == "left" else "left"
        self.toss_key = f"toss_{hand}_to_{self.toss_target}"
        self.status.text = f"{hand.title()} hand  ·  Rolling {direction}"
        self.next_tick = monotonic()
        self.coin_controls(direction)

    def coin_controls(self, active):
        self.running = active is not None
        self.inputs[0].enabled = not self.running
        for key, button in self.buttons.items():
            button.checked = key == active
            if key in ("left", "right"):
                button.enabled = not self.running
            else:
                button.enabled = key == self.toss_key and not self.session.toss

    def toss(self, key, source):
        if not self.buttons[key].enabled:
            return
        if self.session is not None and self.session.can_return and source == self.toss_target:
            # Roll the caught coin back across the receiving hand in the same stage.
            try:
                self.session.start_return()
                self.refresh()
            except (OSError, RuntimeError, ValueError) as exc:
                self.error(exc)
                return
            self.begin_roll(source, self.session.direction)
        elif self.session is None or self.session.toss:
            # A fresh toss starts with a little-to-index roll on the source hand.
            self.roll(source, hand=source)
            if self.session is None:
                return
        if self.running:
            self.toss_queued = True
            self.buttons[key].enabled = False
            self.buttons[key].checked = True
            self.status.text += f"  ·  Toss to {self.toss_target} queued"
        else:
            self.start_toss()

    def start_toss(self):
        try:
            self.session.start_toss()
        except (OSError, RuntimeError, ValueError) as exc:
            self.error(exc)
            return
        if not self.running:
            self.next_tick = monotonic()
            self.refresh()
        self.toss_queued = False
        self.coin_controls(self.toss_key)
        self.status.text = f"Tossing to the {self.toss_target} hand"

    def coin_tick(self):
        if not self.session.step():
            return
        if self.session.toss:
            message = f"Toss complete  ·  {self.toss_target.title()} hand caught the coin"
            if self.session.can_return:
                self.running = False
                self.ready()
                back = "R" if self.toss_target == "left" else "L"
                self.status.text = f"{message}  ·  Toss to {back} to return"
            else:
                self.close(message)
        elif self.toss_queued:
            self.start_toss()
        else:
            # Pause this PhysX stage so a later toss continues from the last finger.
            self.coin_controls(None)
            self.status.text = f"Roll complete  ·  Toss to {self.toss_target} or roll again"

    def spin(self, key):
        if key == "stop" and not self.drive:
            return
        if key != "start" and self.running and self.buttons[key].checked:
            return
        if key == "start":
            self.close()
        if self.session is None:
            try:
                from .penspin import PenSpin

                self.session = PenSpin(self.stage, self.edits)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                self.error(exc)
                return
            self.edits.Clear()
        elif not self.running and key != "stop":
            self.session.resume()
        drive = {"start": 0.95, "forward": 0.95, "reverse": -0.95, "stop": 0.0}[key]
        # Wait at most one second for a transverse grip. Stop always brakes immediately.
        reversing = self.running and drive * self.drive < 0
        self.reverse_by = self.session.tick + 60 if reversing else 0
        self.brake_until = self.session.tick + (0 if drive else 36)
        self.session.last_motion_tick = self.brake_until
        self.drive = drive
        self.running = True
        self.next_tick = monotonic()
        action = self.buttons[key].text if drive else "Braking"
        self.status.text = "Pen Spinning  /  " + ("Switching to " if reversing else "") + action
        for name, button in self.buttons.items():
            button.checked = name == key

    def error(self, exc):
        print(f"Skill {self.scene}: {exc}")
        self.close(f"{str(exc)[:38]} · Reset to retry")
        self.status.tooltip = str(exc)
        if self.run_all is not None:
            self.run_all.enabled = False
        if self.controller or self.scene in ("beanbag_toss", "coin_roll"):
            for key, button in self.buttons.items():
                button.enabled = self.controller is SingleCube and key == 0

    def takeover(self, side):
        if (
            self.controller is AssemblyBench or self.run_all is not None
        ) and self.session is not None:
            self.close("Manual control  ·  Reset to restart")
            if self.run_all is not None:
                self.run_all.enabled = False
            for button in self.buttons.values():
                button.enabled = False
            return
        if self.controller is Carton:
            # Keep the settled carton and goal between moves. A mid-lift
            # override leaves the free box suspended until the user resets.
            if self.running:
                self.close("Manual control  ·  Reset to restart")
                for button in self.buttons.values():
                    button.enabled = False
            return
        if self.session and (side == "right" or self.scene != "pen_spin"):
            self.close()

    def spin_tick(self):
        if self.reverse_by and (self.session.tick >= self.reverse_by or self.session.can_reverse()):
            self.reverse_by = 0
            self.brake_until = self.session.tick + 36
        drive = 0.0 if self.session.tick < self.brake_until else self.drive
        if not self.session.step(-drive if self.reverse_by else drive):
            self.session.show()
            self.close("Pen lost · Grasp & Start to retry")
            return
        if self.drive and self.session.tick == self.brake_until:
            self.status.text = "Pen Spinning  /  " + ("Forward" if self.drive > 0 else "Reverse")
        if not self.drive and self.session.tick >= self.brake_until:
            self.running = False
            self.status.text = "Pen Spinning  /  Stopped"
            return
        if self.session.tick - self.session.last_motion_tick > 150:
            self.running = False
            self.status.text = "Spin stalled · Grasp & Start to retry"
            for button in self.buttons.values():
                button.checked = False

    def update(self):
        now = monotonic()
        if not self.running:
            if self.idle:
                self.idle(self.stage, self.edits, now - self.next_tick)
                self.next_tick = now
            return False
        if now < self.next_tick:
            return False
        # Bound catch-up work after a slow render. Waiting for the next button
        # leaves the simulation paused at the last measured grasp.
        self.next_tick = max(self.next_tick, now - (3 if self.controller else 9) / 60)
        while self.running and self.next_tick <= now:
            if self.sequence is not None:
                self.advance()
            elif self.scene in ("beanbag_toss", "coin_roll"):
                try:
                    if self.scene == "beanbag_toss":
                        self.beanbag_tick()
                    else:
                        self.coin_tick()
                except (OSError, RuntimeError, ValueError) as exc:
                    self.error(exc)
            else:
                self.spin_tick()
            self.next_tick += 1 / 60
        if self.session and self.scene not in ("coin_roll", "beanbag_toss"):
            self.session.show()
            if self.controller and self.index == len(self.buttons):
                if self.controller is Desktop:
                    self.idle = self.session.task.power.idle
                self.session.close()
                self.session = None
        return True
