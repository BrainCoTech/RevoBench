"""Shared, window-local styling for the RevoBench Kit widgets."""

from contextlib import contextmanager
from typing import NamedTuple

from omni import ui
from omni.ui import color as cl

INK = cl("#182944")
MUTED = cl("#53688B")
ACCENT = cl("#305DF5")
LINE = cl("#DBE4F2")
SOFT = cl("#EFF3FA")
WHITE = cl("#FFFFFF")
BOLD = "${fonts}/NVIDIASans_Bd.ttf"
CENTER = ui.Alignment.CENTER


class JointColors(NamedTuple):
    point: int
    text: int
    rail: int
    tint: int


# The same finger keeps its color in all panels.
ARM = JointColors(ACCENT, cl("#244BCE"), cl("#ABC6FF"), cl("#EDF3FF"))
FINGERS = {
    "Thumb": JointColors(cl("#EF8129"), cl("#A94B08"), cl("#FBD7B7"), cl("#FEF5EB")),
    "Index": JointColors(cl("#3475F4"), cl("#2158C6"), cl("#B4CFFF"), cl("#EFF5FF")),
    "Middle": JointColors(cl("#0BAD92"), cl("#007764"), cl("#A7E7DA"), cl("#E9F8F5")),
    "Ring": JointColors(cl("#915CE8"), cl("#6841BB"), cl("#DCC6FA"), cl("#F6F1FF")),
    "Little": JointColors(cl("#E45C98"), cl("#B42D6B"), cl("#F9C7DF"), cl("#FEF0F7")),
}

STYLE = {
    "Window": {"background_color": WHITE, "border_width": 0, "border_color": WHITE},
    "Slider": {"background_color": SOFT, "color": INK, "secondary_color": ARM.rail},
    "Label": {"color": MUTED, "font_size": 16, "font": "${fonts}/NVIDIASans_Md.ttf"},
    "Label::title": {"color": INK, "font_size": 20, "font": BOLD},
    "Label::section": {"color": INK, "font_size": 16, "font": BOLD},
    "Label::hint:checked": {"color": cl("#A62D31"), "font": BOLD},
    "Label::joint:checked": {"color": ARM.text, "font": BOLD},
    "Label::joint:hovered": {"color": ACCENT, "font": BOLD},
    "Label::small": {"color": MUTED, "font_size": 14},
    "Button.Label": {"font_size": 16, "font": "${fonts}/NVIDIASans_Md.ttf", "color": INK},
    "Button.Label:checked": {"color": WHITE},
    "Button.Label::segment": {"color": MUTED, "font": BOLD},
    "Button.Label::segment:checked": {"color": ARM.text},
    "Button.Label::skill": {"color": WHITE, "font": BOLD},
    "Button.Label::skill:disabled": {"color": MUTED},
    "Button.Label::skill:checked": {"color": WHITE},
    "Button.Label::stop": {"color": cl("#A62D31")},
    "Button": {
        "background_color": SOFT,
        "border_radius": 7,
        "padding": 1,
        "margin": 0,
    },
    "Button:hovered": {"background_color": cl("#DFE8FF")},
    "Button:pressed": {"background_color": cl("#CCD9FF")},
    "Button:checked": {"background_color": ACCENT},
    "Button::skill": {"background_color": ACCENT},
    "Button::skill:hovered": {"background_color": cl("#2249D4")},
    "Button::stop": {"background_color": cl("#FCE8E7")},
    "Button::skill:disabled": {"background_color": SOFT},
    "Button::running:disabled": {"background_color": cl("#087964"), "border_radius": 7},
    "Button.Label::running:disabled": {"color": WHITE, "font": BOLD},
    "Button::skill:checked": {"background_color": cl("#087964")},
    "Button::segment": {"background_color": SOFT},
    "Button::segment:hovered": {"background_color": cl("#DFE8FF")},
    "Button::segment:checked": {"background_color": WHITE},
    "ComboBox": {
        "background_color": SOFT,
        "color": INK,
        "font_size": 16,
        "border_radius": 6,
        "secondary_color": ARM.rail,
    },
    "ComboBox:hovered": {"background_color": cl("#DFE8FF")},
    "ComboBox:selected": {"background_color": ARM.rail},
    "Button::step": {"background_color": WHITE},
    "Button.Label::step": {"color": ARM.text, "font": BOLD},
    "Button::step:disabled": {"background_color": WHITE, "border_radius": 7},
    "Button.Label::step:disabled": {"color": MUTED},
    "Field": {"background_color": SOFT, "color": INK, "font_size": 16, "border_radius": 6},
    "Field:disabled": {"background_color": SOFT, "color": MUTED},
}
for name, (_, text, rail, tint) in FINGERS.items():
    STYLE["Button.Label::" + name] = {"color": text, "font_size": 15}
    STYLE["Button.Label::" + name + ":checked"] = {"color": WHITE}
    STYLE["Button::" + name] = {"background_color": tint}
    STYLE["Button::" + name + ":hovered"] = {"background_color": rail}
    STYLE["Button::" + name + ":checked"] = {"background_color": text}


@contextmanager
def inset(x, y, color=WHITE, radius=0, **kwargs):
    with ui.ZStack(**kwargs):
        ui.Rectangle(style={"background_color": color, "border_radius": radius})
        with ui.VStack():
            ui.Spacer(height=y)
            with ui.HStack():
                ui.Spacer(width=x)
                yield
                ui.Spacer(width=x)
            ui.Spacer(height=y)


def panel(title, width, height):
    # Mirrored controls and sensor images change from other windows.
    window = ui.Window(
        title,
        width=width,
        height=height,
        padding_x=0,
        padding_y=0,
        raster_policy=ui.RasterPolicy.NEVER,
        flags=ui.WINDOW_FLAGS_NO_SCROLLBAR | ui.WINDOW_FLAGS_NO_CLOSE,
    )
    window.frame.set_style(STYLE)
    return window
