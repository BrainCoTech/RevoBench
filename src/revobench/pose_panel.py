"""Joint curves for the native pose editor. The USD stage is the source of truth."""

from functools import partial

import numpy as np
from omni import ui

from .joints import begin_stroke, joint_angles, joint_model
from .viewer_style import (
    ACCENT,
    ARM,
    BOLD,
    CENTER,
    FINGERS,
    INK,
    LINE,
    SOFT,
    WHITE,
    inset,
)

ARM_LABELS = [f"J{i}" for i in range(1, 8)]
HAND_LABELS = ["CMP", "CMR", "MCP", "PIP", "DIP"] + ["MPR", "MCP", "PIP", "DIP"] * 4
PADDING = 15


class Curve:
    def __init__(self, editor, hand, *, inline=False):
        self.editor, self.hand = editor, hand
        self.offset = 7 if hand else 0
        self.labels = HAND_LABELS if hand else ARM_LABELS
        self.drag = None
        self.names, self.values, self.rails = [], [], []
        groups = [("Arm", 7, ARM)]
        if hand:
            groups = [
                (name, 5 if name == "Thumb" else 4, colors) for name, colors in FINGERS.items()
            ]
        self.titles = [name for name, count, _ in groups for _ in range(count)]
        if not inline:
            with ui.HStack(height=28, spacing=8):
                ui.Label("Hand" if hand else "Arm", name="title", width=0)
                with inset(0, 0, SOFT, 6, width=56):
                    ui.Label(f"{len(self.labels)} DOF", name="small", alignment=CENTER)
                ui.Spacer()
                ui.Label("Degrees", name="small", width=0)
        if hand or inline:
            with ui.HStack(height=20 if inline else 24):
                for name, count, colors in groups:
                    ui.Label(
                        name,
                        alignment=CENTER,
                        width=ui.Fraction(count),
                        style={"color": colors.text, "font": BOLD},
                    )
        with ui.HStack(height=20 if inline else 23) as self.readouts:
            for _ in self.labels:
                self.values.append(
                    ui.Label(
                        "",
                        alignment=CENTER,
                        style={
                            "color": INK,
                            "font": BOLD,
                            "font_size": 14 if hand or inline else 17,
                        },
                    )
                )
        with ui.ZStack(height=ui.Fraction(1.15 if hand else 1)):
            with ui.HStack():
                for _, count, colors in groups:
                    with inset(1, 0, WHITE, width=ui.Fraction(count)):
                        ui.Rectangle(style={"background_color": colors.tint, "border_radius": 12})
            curves = ui.ZStack()
            with ui.HStack():
                for _, count, colors in groups:
                    for _ in range(count):
                        self.rail(colors)
            with curves:
                for a, b in zip(self.rails, self.rails[1:]):
                    ui.FreeBezierCurve(
                        a[1],
                        b[1],
                        start_tangent_width=ui.Percent(40),
                        start_tangent_height=0,
                        end_tangent_width=ui.Percent(-40),
                        end_tangent_height=0,
                        style={"color": INK if hand else ACCENT, "border_width": 2},
                    )
            self.area = ui.InvisibleButton(
                identifier=("direct_" if inline else "") + ("hand_curve" if hand else "arm_curve"),
                mouse_pressed_fn=self.press,
                mouse_moved_fn=self.move,
                mouse_released_fn=self.release,
            )
        with ui.HStack(height=20):
            for i, name in enumerate(self.labels):
                self.names.append(
                    ui.Label(
                        name,
                        name="joint",
                        alignment=CENTER,
                        style={"font_size": 12 if hand else 14},
                        mouse_pressed_fn=lambda *_, j=i: editor.focus(self.offset + j),
                        tooltip=self.title(i) + " · Select for 1° steps",
                    )
                )

    def rail(self, colors):
        size = 10 if self.hand else 13
        width = 6 if self.hand else 9
        with ui.HStack():
            ui.Spacer()
            with ui.VStack(width=size):
                ui.Spacer(height=PADDING - size / 2)
                with ui.HStack() as top:
                    ui.Spacer()
                    ui.Rectangle(
                        width=width,
                        style={"background_color": WHITE, "border_radius": 4},
                    )
                    ui.Spacer()
                dot = ui.Circle(
                    height=size,
                    style={
                        "background_color": colors.point,
                        "border_color": WHITE,
                        "border_width": 1.5,
                    },
                )
                with ui.HStack() as bottom:
                    ui.Spacer()
                    ui.Rectangle(
                        width=width,
                        style={"background_color": colors.rail, "border_radius": 4},
                    )
                    ui.Spacer()
                ui.Spacer(height=PADDING - size / 2)
            ui.Spacer()
        self.rails.append((top, dot, bottom))

    def title(self, index):
        return f"{self.titles[index]} {self.labels[index]}"

    def update(self, angles, bounds):
        for i, (top, _, bottom) in enumerate(self.rails):
            angle = angles[self.offset + i]
            low, high = bounds[self.offset + i]
            level = min(0.9999, max(0.0001, (angle - low) / (high - low)))
            top.height, bottom.height = ui.Fraction(1 - level), ui.Fraction(level)
            self.values[i].text = str(round(angle))

    def press(self, x, y, button, *_):
        if button == 0:
            self.drag = self.editor.begin(self.hand)
            self.last = None
            self.move(x, y)

    def move(self, x, y, *_):
        if not self.drag:
            return
        area = self.area
        column = int((x - area.screen_position_x) * len(self.labels) / max(area.computed_width, 1))
        column = min(max(0, column), len(self.labels) - 1)
        fraction = (y - area.screen_position_y - PADDING) / max(
            area.computed_height - 2 * PADDING, 1
        )
        level = float(np.clip(1 - fraction, 0, 1))
        if self.last == (column, level):
            return
        # Fill columns skipped by fast horizontal movements, in either direction.
        start, value = self.last or (column, level)
        count = max(1, abs(column - start))
        columns = np.linspace(start, column, count + 1, dtype=int)[1:]
        levels = np.linspace(value, level, count + 1)[1:]
        self.last = column, level
        self.editor.apply(self.drag, columns, levels, self.offset + column)

    def release(self, x, y, *_):
        self.move(x, y)
        self.drag = None


class PosePanel:
    def __init__(self, stage, edits, skills, refresh):
        self.stage, self.edits = stage, edits
        self.skills, self.refresh = skills, refresh
        self.side = "right"
        self.direct = ()
        self.expanded = False
        self.compact = False
        self.selected = None
        with ui.HStack(height=36, spacing=6):
            self.hands = {
                side: ui.Button(
                    side.title() + " arm",
                    identifier="pose_" + side,
                    clicked_fn=partial(self.select, side),
                )
                for side in ("left", "right")
            }
        ui.Rectangle(height=1, style={"background_color": LINE})
        self.arm = Curve(self, False)
        ui.Rectangle(height=1, style={"background_color": LINE})
        self.hand = Curve(self, True)

    def build_direct(self):
        """Draw the same joints horizontally while the sensor feeds stay visible."""
        with ui.HStack(height=34, spacing=10):
            ui.Label("Direct Control", name="title", width=138)
            with ui.HStack(width=130, spacing=4):
                self.sides = {
                    side: ui.Button(
                        side.title(),
                        identifier="hand_" + side,
                        clicked_fn=partial(self.select, side),
                    )
                    for side in self.hands
                }
            with inset(10, 3, SOFT, 7), ui.HStack(spacing=5):
                self.info = ui.Label("", name="hint", identifier="pose_info", elided_text=True)
                self.steps = [
                    ui.Button(
                        text,
                        width=44,
                        identifier="step_" + str(delta),
                        clicked_fn=partial(self.step, delta),
                        name="step",
                        tooltip="Select a joint on the curve to adjust it by one degree.",
                    )
                    for delta, text in ((-1, "-1°"), (1, "+1°"))
                ]

        with ui.HStack(spacing=8):
            with ui.VStack(width=ui.Fraction(8)):
                arm = Curve(self, False, inline=True)
            ui.Rectangle(width=1, style={"background_color": LINE})
            with ui.VStack(width=ui.Fraction(21)):
                hand = Curve(self, True, inline=True)
        self.direct = arm, hand

    def select(self, side):
        self.side = side
        for name, button in self.hands.items():
            self.sides[name].checked = button.checked = name == side
        self.bounds = joint_model(self.side).bounds
        self.clear()
        self.update()

    def clear(self):
        for curve in (*self.direct, self.arm, self.hand):
            curve.drag = None
        self.selected = None

    def resize(self, width, *, inline=False):
        if inline:
            self.compact = width < 795
            width = (width - 49) * 21 / 29
        hand = self.direct[1] if inline else self.hand
        short = {"CMP": "C", "CMR": "R", "MPR": "R", "MCP": "M", "PIP": "P", "DIP": "D"}
        for label, name in zip(hand.names, HAND_LABELS):
            label.text = short[name] if width < 510 else name
        # Stagger three-character values when a narrow column cannot fit them.
        hand.readouts.height = ui.Pixel(30 if width < 470 else 20 if inline else 23)
        for i, value in enumerate(hand.values):
            align = ui.Alignment.CENTER_TOP if i % 2 == 0 else ui.Alignment.CENTER_BOTTOM
            value.alignment = align if width < 470 else CENTER
        self.focus(self.selected, self.info.checked)

    def active_curves(self):
        return (*self.direct, self.arm, self.hand) if self.expanded else self.direct

    def update(self):
        self.angles = joint_angles(self.stage, self.side)
        for curve in self.active_curves():
            curve.update(self.angles, self.bounds)
        self.focus(self.selected)

    def focus(self, index, blocked=False):
        self.selected = index
        for curve in self.active_curves():
            for i, name in enumerate(curve.names):
                name.checked = index == i + curve.offset
        self.info.checked = blocked
        for button in self.steps:
            button.enabled = index is not None
        if index is None:
            self.info.tooltip = ""
            if self.skills.running:
                self.info.text = (
                    "Drag a joint to take control."
                    if self.compact
                    else "Following skill  ·  Drag a joint to take control."
                )
            else:
                self.info.text = (
                    "Click or drag to set angles."
                    if self.compact
                    else "Click or drag across joints to set angles in degrees."
                )
            return
        title = self.hand.title(index - 7) if index >= 7 else self.arm.title(index)
        low, high = self.bounds[index]
        limits = f"{low:.1f}° to {high:.1f}°"
        self.info.tooltip = f"{title}  ·  {limits}"
        value = f"{title}   {self.angles[index]:.1f}°"
        if blocked:
            value += "   /   Limit"
        elif not self.compact:
            value += "   /   " + limits
        self.info.text = value

    def begin(self, hand):
        self.skills.takeover(self.side)
        return begin_stroke(self.stage, self.edits, self.side, hand)

    def apply(self, draw, columns, levels, index):
        if draw(columns, levels):
            self.selected = index
            self.refresh()
        else:
            self.focus(index, blocked=True)

    def step(self, delta):
        i = self.selected
        if i is None:
            return
        hand = i >= 7
        low, high = self.bounds[i]
        level = (self.angles[i] + delta - low) / (high - low)
        self.apply(self.begin(hand), [i - 7 if hand else i], [level], i)
