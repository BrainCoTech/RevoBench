"""Build four industrial markers and their free-standing desk organizers in mm."""

import numpy as np
from build_common import xform
from build_desk_stationery import (
    TEXTURES,
    Assembly,
    layers,
    materials,
    save,
    turned,
    wall,
    wrap,
)
from build_open_stapler import plate
from PIL import Image, ImageDraw, ImageFont
from pxr import UsdGeom

TABLE = 822.5
INKS = {
    "red": (198, 36, 54),
    "blue": (23, 117, 203),
    "amber": (240, 153, 28),
    "green": (0, 151, 112),
}
PENS = (("blue", 90, 289, -15), ("amber", 53, 387, 12), ("green", 232, 451, 4))


def print_sleeve(key, length, number):
    """Pad-printed rings and stippled elastomer on the same continuous grip surface."""
    color = INKS[key]
    white, graphite = (235, 233, 221), (32, 44, 57)
    scale = 12
    width = 696
    image = Image.new("RGB", (width, round(scale * length)), white)
    draw = ImageDraw.Draw(image)

    def band(a, b, shade):
        draw.rectangle((0, round(scale * a), width, round(scale * b)), shade)

    for a, b, shade in (
        (0, 4, color),
        (4, 6, graphite),
        (6, 6.7, color),
        (8, 8.6, color),
        (18, 58, graphite),
        (58, 62, color),
        (63.5, 64.2, color),
        (length - 16, length - 14, color),
        (length - 13, length - 12.5, graphite),
        (length - 10, length, color),
    ):
        band(a, b, shade)
    for y in range(20 * scale, 56 * scale, 10):
        for x in range(y % 4 * 2, width, 10):
            draw.ellipse((x, y, x + 4, y + 4), (51, 66, 81))
    for y in (21, 23, 53, 55):
        band(y, y + 0.35, (16, 26, 39))
    # Two opposed imprints remain legible when the marker rolls.
    stamp = Image.new("RGB", (530, 108), white)
    label = ImageDraw.Draw(stamp)
    label.rounded_rectangle((3, 6, 94, 101), radius=18, fill=color)
    label.text((49, 53), f"{number:02}", fill=white, font=ImageFont.load_default(54), anchor="mm")
    label.text((111, 2), "MARKER", fill=graphite, font=ImageFont.load_default(64))
    label.text((115, 72), "FELT TIP   /   3.0 mm", fill=graphite, font=ImageFont.load_default(26))
    label.polygon([(411, 33), (493, 33), (514, 53), (493, 73), (411, 73)], fill=color)
    for x in (0, width // 2, width):
        image.paste(stamp.transpose(Image.Transpose.ROTATE_90), (x - 54, 67 * scale))
    filename = f"desk_pens_{key}.png"
    image.save(TEXTURES / filename)
    return filename


def engraved_sleeve():
    # Brushed anodized finish with shallow vertical pinstripes and machined edge lines.
    y, x = np.mgrid[:768, :1536]
    rng = np.random.default_rng(26)
    grain = rng.normal(0, 1.3, x.shape) + rng.normal(0, 1.8, 1536)
    rgb = np.array([43, 87, 94]) + grain[:, :, None]
    knurl = (y > 64) & (y < 704)
    rgb[knurl & (x % 24 < 3)] *= 0.72
    rgb[knurl & (x % 24 == 3)] *= 1.22
    rgb[(y == 42) | (y == 726)] *= 1.7
    rgb[(y == 44) | (y == 728)] *= 0.6
    filename = "desk_pens_anodized.png"
    Image.fromarray(rgb.astype("uint8")).save(TEXTURES / filename)
    return filename


def palette(stages):
    specs = {
        "graphite": ((0.022, 0.036, 0.052), 0.42, 0.33, 0.65, 0.52),
        "teal": ((0.012, 0.087, 0.102), 0.36, 0.34, 0.62, 0.48, engraved_sleeve()),
        "brass": ((0.67, 0.44, 0.18), 0.86, 0.29, 0.4, 0.3),
        "steel": ((0.61, 0.66, 0.70), 0.9, 0.24, 0.33, 0.26),
        "felt": ((0.49, 0.009, 0.018), 0.0, 0.87, 0.64, 0.55),
        "rubber": ((0.022, 0.028, 0.033), 0.0, 0.74, 0.95, 0.85),
    }
    for i, (key, rgb) in enumerate(INKS.items(), 1):
        tint = tuple((np.array(rgb) / 255) ** 2.2)
        specs[key] = (tint, 0.10, 0.32, 0.95, 0.85)
        length = 140 if key == "red" else 133.7
        specs[key + "_print"] = (
            (0.88, 0.86, 0.80),
            0.0,
            0.42,
            0.95,
            0.85,
            print_sleeve(key, length, i),
        )
    return materials(*stages, specs)


def marker_frame(pen):
    parents = []
    for root in (pen.display, pen.body):
        prim = xform(root.GetStage(), str(root.GetPath()) + "/shape", (0, 0, 0))
        UsdGeom.Xformable(prim).AddRotateYOp().Set(90)
        parents.append(prim)
    return parents


def clip(pen, roots, end, sign):
    # A folded steel clip on the upper side of the cap, clear of both pinch pads.
    for name, a, b, width, low, high, radius in (
        ("mount", 3.0, 8.0, 4.8, 9.05, 10.8, 1.6),
        ("spring", 3.0, 37.5, 4.8, 10.8, 11.55, 2.3),
        ("toe", 32.0, 36.0, 4.0, 9.55, 10.8, 1.95),
    ):
        p = plate(a, b, width, low, high, radius, 0.24)
        pen.part(
            "clip_" + name, "steel", np.c_[-p[:, 2], p[:, 1], end + sign * p[:, 0]], parent=roots
        )


def pens(stages, finishes):
    for key, x, y, yaw in (("red", -202, 415, -12), *PENS):
        loose = key == "red"
        name = "marker" if loose else key + "_pen"
        pen = Assembly(stages, finishes, name, (x, y, TABLE + 9.3), yaw)
        roots = marker_frame(pen)
        tail, end = (-79, 61) if loose else (-90.7, 43)
        # Convex cooking can discard facets on long, thin parts. Split at the
        # bevels so the 48 flats on the barrel reach the table and both pads.
        for section, profile in (
            ("heel", ((tail, 7.7), (tail + 0.55, 8.75), (tail + 1.6, 9.2))),
            ("barrel", ((tail + 1.6, 9.2), (end - 0.8, 9.2))),
            ("shoulder", ((end - 0.8, 9.2), (end, 8.6))),
        ):
            pen.part(
                section,
                key + "_print",
                turned(*profile),
                parent=roots,
                radial=True,
                uv=wrap(tail, end),
            )
        if loose:
            profiles = (
                ("ferrule", "steel", ((61, 5.9), (63.5, 5.9))),
                ("nose", "graphite", ((63.5, 5.8), (72, 5.8), (75, 4.1), (76, 3.4))),
                ("nib", "felt", ((76, 2.75), (80, 2.75), (82, 2.2), (83, 1.15))),
            )
        else:
            profiles = (
                ("ferrule", "brass", ((43, 8.8), (44.4, 8.8))),
                ("lid", key, ((44.4, 9.0), (45, 9.2), (80.5, 9.2), (82, 8.8), (83, 7.7))),
                ("crown", "graphite", ((83, 7.65), (84.5, 7.65))),
                ("button", key, ((84.5, 6.2), (85.7, 5.9), (86.2, 5.2))),
            )
            clip(pen, roots, 83, -1)
        for part, tint, profile in profiles:
            pen.part(part, tint, turned(*profile), parent=roots, radial=True)
        pen.weigh(0.022)

    cap = Assembly(stages, finishes, "cap", (192, 366, TABLE + 9.3), 19)
    roots = marker_frame(cap)
    cap.part("button", "graphite", turned((-24, 6.4), (-23, 7.6)), parent=roots, radial=True)
    cap.part(
        "crown",
        "red",
        turned((-23, 7.6), (-22, 8.8), (-21, 9.2), (-3, 9.2)),
        parent=roots,
        radial=True,
    )
    for name, tint, profile in (
        ("tube", "red", ((-3, 9.2, 6.1), (19, 9.2, 6.1))),
        ("band", "brass", ((19, 9.2, 6.1), (20, 9.2, 6.1))),
        ("mouth", "red", ((20, 9.2, 6.1), (23.5, 9.2, 7.85), (24, 8.95, 8.1))),
    ):
        for i, sector in enumerate(wall(*profile)):
            cap.part(f"{name}_{i}", tint, sector, parent=roots, radial=True)
    clip(cap, roots, -24, 1)
    cap.weigh(0.006)


def organizers(stages, finishes):
    cup = Assembly(stages, finishes, "cup", (59, 539, TABLE + 0.1))
    cup.part("pad", "rubber", turned((0, 34), (1.6, 34)), radial=True)
    cup.part("foot", "brass", turned((1.6, 35), (2.8, 37.5), (6, 37.5)), radial=True)
    for name, tint, profile in (
        ("wall", "teal", ((6, 37.5, 31), (8, 38, 31), (88, 38, 31))),
        ("collar", "red", ((88, 38, 31), (90.5, 38, 31))),
        ("rim", "brass", ((90.5, 38, 31), (91.4, 38, 31), (92, 37.4, 31.6))),
    ):
        for j, sector in enumerate(wall(*profile)):
            cup.part(
                f"{name}_{j}", tint, sector, radial=True, uv=wrap(6, 88) if tint == "teal" else None
            )
    cup.weigh(0.248)

    tray = Assembly(stages, finishes, "caddy", (225, 560, TABLE + 0.1))
    tray.part("sole", "rubber", plate(-116, 116, 70, 0, 2, 13, 0.55))
    tray.part("trim", "brass", plate(-118, 118, 73, 2, 3.3, 15, 0.26))
    tray.part("base", "graphite", plate(-119.5, 119.5, 76, 3.3, 10, 16, 1.5))
    for i, (key, *_) in enumerate(PENS):
        frames = [
            xform(root.GetStage(), f"{root.GetPath()}/well_{i}", ((i - 1) * 81, 0, 10))
            for root in (tray.display, tray.body)
        ]
        for name, tint, profile in (
            ("foot", key, ((0, 30, 24), (1.5, 31, 24), (5, 31, 24))),
            ("sleeve", "teal", ((5, 31, 24), (82, 31, 24))),
            ("reveal", "brass", ((82, 31, 24), (83, 31, 24))),
            ("collar", key, ((83, 31, 24), (92, 31, 24), (93.5, 30.5, 24.5), (94, 29.5, 25.5))),
        ):
            for j, sector in enumerate(wall(*profile)):
                tray.part(
                    f"{name}_{j}",
                    tint,
                    sector,
                    parent=frames,
                    radial=True,
                    uv=wrap(5, 82) if tint == "teal" else None,
                )
    tray.weigh(0.46)


def main():
    stages = layers()
    finishes = palette(stages)
    pens(stages, finishes)
    organizers(stages, finishes)
    # The tactile target menu follows the display prim order.
    stages[0].GetPrimAtPath("/World/Objects").SetChildrenReorder(
        ["marker", "cap", "cup", "caddy", *(key + "_pen" for key, *_ in PENS)]
    )
    save(*stages, "desk_pens")


if __name__ == "__main__":
    main()
