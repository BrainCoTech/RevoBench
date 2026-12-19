"""Native Skills buttons. Only the selected action owns the PhysX scene."""

from functools import partial
from time import monotonic

from omni import ui

from .appliances import Kettle, Pot, Stapler
from .bucket import Bucket
from .burr import Burr
from .carton import Carton
from .charger import Charger
from .coffee import Coffee
from .cube_reorient import SingleCube, checkpoint
from .cup import Cup
from .desk_tidy import DeskTidy
from .desktop import Desktop
from .dice import Dice
from .fasten_screw import FastenScrew
from .folder_store_pen import FolderStorePen
from .glasses import Glasses
from .hammer import Hammer
from .insert_pen import InsertPen
from .insertion import InsertPeg, InsertPipette
from .jenga import Jenga
from .kitchen import Kitchen
from .knob import Knob
from .labyrinth import Labyrinth
from .lens_swap import LensSwap
from .oven import Oven
from .physics import Manipulation
from .pipette import Pipette
from .power_drill import PowerDrill
from .stack import Stack
from .turntable import Turntable
from .typing_task import Typing

CONTROLLERS = {
    "carry_dutch_oven": Oven,
    "coffee_handle_turn": Coffee,
    "cube_reorient": SingleCube,
    "cup_hang": Cup,
    "dj_turntable": Turntable,
    "double_dice_reorient": Dice,
    "fasten_screw": FastenScrew,
    "fold_glasses": Glasses,
    "folder_store_pen": FolderStorePen,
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
    "open_stapler": Stapler,
    "plug_charger": Charger,
    "power_drill": PowerDrill,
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
    return scene in CONTROLLERS or scene == "pen_spin"


class Skills:
    def __init__(self, stage, edits, touch, refresh):
        self.stage, self.edits, self.touch = stage, edits, touch
        self.refresh = refresh
        self.session = None
        self.buttons = {}
        self.scene = ""
        ui.Label("Skills", name="title", height=21)
        self.frame = ui.Frame()

    def select(self, scene):
        self.close()
        self.scene = scene
        self.controller = CONTROLLERS.get(scene)
        self.frame.clear()
        self.buttons = {}
        self.inputs = []
        with self.frame:
            if not has_skills(scene):
                ui.Label("None", identifier="no_skills")
                return
            with ui.VStack(spacing=3):
                self.status = ui.Label("", height=17, identifier="skill_status")
                with ui.HStack(spacing=5):
                    if self.controller is Typing:
                        self.inputs.append(
                            ui.StringField(
                                identifier="type_text", width=ui.Fraction(3), tooltip="Text to type"
                            )
                        )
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
                        for i, title in enumerate(self.controller.actions):
                            self.buttons[i] = ui.Button(
                                title,
                                name="skill",
                                identifier="skill_" + title.lower().replace(" ", "_"),
                                clicked_fn=partial(self.start, i),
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
        elif self.controller is Dice:
            self.status.text = "Choose the top face for each die"
        elif self.controller is SingleCube:
            self.status.text = "Right hand  ·  Scramble to begin"
        self.status.tooltip = ""
        for widget in self.inputs:
            widget.enabled = True
        for key, button in self.buttons.items():
            button.checked = False
            button.enabled = self.scene == "pen_spin" or self.controller is Carton or key == 0

    def close(self, message=None):
        if self.session is not None:
            self.session.close()
            self.session = None
        self.sequence = None
        self.running = False
        self.idle = None
        self.drive = 0.0
        self.index = 0
        if self.buttons:
            self.ready()
            if message:
                self.status.text = message

    def start(self, index):
        if self.controller is SingleCube and index == 0:
            self.close()
        if self.running or not self.buttons[index].enabled:
            return
        if self.controller is Typing and not self.inputs[0].model.as_string:
            self.status.text = "Enter text first"
            return
        try:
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
            if self.controller is SingleCube and index == 0:
                mode = self.inputs[0].model.get_item_value_model().as_int
                task.depth = (0, 3, 6)[mode]
            elif self.controller is Typing:
                task.text = self.inputs[0].model.as_string
            elif self.controller is Dice:
                task.faces = tuple(
                    field.model.get_item_value_model().as_int + 1 for field in self.inputs
                )
            for widget in self.inputs:
                widget.enabled = False
            self.last_target = None
            self.sync_target()
            self.sequence = task.run(self.session, index)
            self.running = True
            self.next_tick = monotonic()
            for key, button in self.buttons.items():
                button.checked = key == index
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
        self.index += 1
        self.running = False
        self.sequence = None
        if self.controller in (Dice, Typing):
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
        else:
            self.status.text = f"{title} complete  ·  Reset to repeat"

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
        if self.controller:
            for key, button in self.buttons.items():
                button.enabled = self.controller is SingleCube and key == 0

    def takeover(self, side):
        if self.controller is Carton:
            # Keep the settled carton and goal between moves. A mid-lift
            # override leaves the free box suspended until the user resets.
            if self.running:
                self.close("Manual control  ·  Reset to restart")
                for button in self.buttons.values():
                    button.enabled = False
            return
        if self.session and (side == "right" or self.controller):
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
            else:
                self.spin_tick()
            self.next_tick += 1 / 60
        if self.session:
            self.session.show()
            if self.controller and self.index == len(self.buttons):
                if self.controller is Desktop:
                    self.idle = self.session.task.power.idle
                self.session.close()
                self.session = None
        return True
