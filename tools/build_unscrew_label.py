"""Generate the original ALTA wrap and lid artwork in one portable sRGB atlas."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ATLAS = (4096, 2048)
LABEL = 1234
TILE = 864
PAPER = "#f6f6ec"
NAVY = "#07304b"
TEAL = "#027586"
SUN = "#f09a4b"


def bottle_tint():
    """Variation in the moulded wall and the absorption tint of the filled section."""
    # Two exposed lengths of the blow mould, omitting the wrap between them.
    w = ATLAS[0] - TILE
    h = ATLAS[1] - LABEL
    z = np.linspace(182, -2, h)[:, None]
    a = 2 * np.pi * np.arange(w)[None, :] / w
    emboss = 0.38 * np.sin(8 * a + z / 23) + 0.15 * np.sin(19 * a - z / 15)
    # The thinner shoulder is clearer. Small changes in optical thickness
    # follow the draw lines, the lobes at the heel and the pressed-in ribs.
    melt = np.sin(38 * a + 1.4 * np.cos(z / 6) + 4 * emboss)
    value = 0.48 + 0.075 * emboss + 0.022 * melt
    value += 0.061 * np.cos(8 * a + 0.21 * z) + 0.017 * np.cos(17 * a + 0.17 * z)
    for h0 in (22.4, 32.4, 41.75, 50.6, 60, 122, 131, 142.2):
        d = z - h0 + 0.25 * emboss
        value -= 0.40 * np.exp(-((d / 1.48) ** 2))
        value += 0.19 * np.exp(-(((d - 2.2) / 0.82) ** 2))
        value += 0.26 * np.exp(-(((d + 1.75) / 0.62) ** 2))
    value += 0.25 * np.sin(8 * a) ** 2 * np.exp(-(((z - 11) / 5) ** 2))
    value -= 0.32 * np.clip((16 - z) / 10, 0, 1)
    value += np.cos(16 * a + z / 6) * 0.14 * np.exp(-(((z - 5) / 9) ** 2))
    # Meniscus and the rolled transition into the neck.
    value += 0.14 * (z > 155) - 0.35 * np.exp(-(((z - 154.6) / 0.85) ** 2))
    value += 0.25 * np.exp(-(((z - 155.6) / 0.5) ** 2))
    value -= 0.19 * np.exp(-(((z - 175) / 2.5) ** 2))
    colors = np.array(
        [(42, 95, 116), (103, 157, 178), (157, 197, 216), (209, 227, 230), (241, 248, 246)]
    )
    rgb = np.stack([np.interp(value, np.linspace(0, 1, 5), row) for row in colors.T], axis=2)
    # Fine condensation speckles on the cold part of the bottle.
    image = Image.fromarray(rgb.astype("B"))
    draw = ImageDraw.Draw(image, "RGBA")
    rng = np.random.default_rng(1102)
    for _ in range(1420):
        x, y = rng.integers((6, 6), (w - 6, h - 6))
        if 60 < z[y, 0] < 121 or z[y, 0] > 155:
            continue
        r = int(rng.choice([1, 1, 1, 2, 2, 3]))
        draw.ellipse((x - r, y - r, x + r, y + r), (20, 66, 94, 39))
        draw.arc((x - r, y - r, x + r, y + r), 15, 145, (247, 254, 255, 105), 1)
        draw.point((x - 1, y - 1), (255, 255, 255, 195))
    return image


def artwork():
    atlas = Image.new("RGB", ATLAS, PAPER)
    draw = ImageDraw.Draw(atlas)
    width = ATLAS[0]
    centre = width // 2
    rng = np.random.default_rng(271)

    def text(x, y, label, size, ink=NAVY, spacing=0):
        face = ImageFont.load_default(size)
        lengths = [face.getlength(c) + spacing for c in label]
        x -= (sum(lengths) - spacing) / 2
        for c, extent in zip(label, lengths, strict=True):
            draw.text((round(x), y), c, ink, font=face, anchor="lm")
            x += extent

    def stripe(y, h, color):
        draw.rectangle((0, y, width, y + h - 1), color)

    def peak(x, y, size, color):
        points = [(0, 1), (0.406, 0), (0.594, 0), (1, 1), (0.788, 1), (0.5, 0.261), (0.212, 1)]
        draw.polygon([(x + size * a, y + size * b) for a, b in points], color)
        draw.ellipse((x + 0.4 * size, y + 0.71 * size, x + 0.6 * size, y + 0.91 * size), SUN)

    # Fine contours continue through the wrap seam.
    xs = np.arange(0, width + 1, 4)
    t = xs * 2 * np.pi / width
    for i in range(34):
        ys = 70 + i * 24 + 78 * np.cos(4 * t + 0.042 * i) + 33 * np.sin(8 * t - 0.064 * i)
        draw.line(list(zip(xs.tolist(), ys.tolist())), "#d1e6df", 2)
    stripe(0, 18, TEAL)
    stripe(18, 80, NAVY)
    stripe(98, 6, SUN)
    text(centre, 57, "ALPINE  COLLECTION", 36, PAPER, 10)

    # Geometric wordmark with two open peaks and sunrise counters.
    peak(centre - 447, 202, 224, NAVY)
    peak(centre + 223, 202, 224, NAVY)
    draw.polygon(
        [(1843, 202), (1891, 202), (1891, 382), (2000, 382), (2000, 426), (1843, 426)], NAVY
    )
    draw.rectangle((2020, 202, 2227, 245), NAVY)
    draw.rectangle((2100, 245, 2147, 426), NAVY)
    text(centre, 502, "NATURAL SPRING WATER", 48, NAVY, 6)
    draw.ellipse((2180, 557, 2392, 769), SUN)

    # Layered ridgelines from periodic control points with progressively
    # finer detail. The snow and shaded faces follow the same silhouette.
    for j, color in enumerate(("#afd7d8", "#72b9c6", "#328ea4", "#146081", NAVY)):
        y = 729 + 58 * j + 45 * np.sin(3 * t + 2.4 * j) + 31 * np.cos(9 * t + j)
        for n, scale in ((24, 38), (72, 18), (200, 6), (450, 3)):
            noise = rng.normal(0, scale, n)
            y += np.interp(xs, np.linspace(0, width, n + 1), np.r_[noise, noise[0]])
        if j == 1:
            y -= 166 * np.maximum(0, 1 - abs(xs - 1960) / 338)
        draw.polygon([(0, LABEL), *zip(xs.tolist(), y.tolist()), (width, LABEL)], color)
        if j in (1, 2):
            left = np.r_[y[-10:-1], y[:-9]]
            for k in np.flatnonzero((left > y) & (y < 830)):
                x0, h = int(xs[k]), y[k]
                draw.polygon(
                    [(x0, h), (x0 + 4, h + 1), (x0 - 0.8 * (left[k] - h), left[k] + 12)],
                    PAPER if j == 1 and h < 723 else "#b6e1dd",
                )
    for i in range(9):
        y = 1140 + 12 * i + 11 * np.sin(6 * t + i / 6) + 7 * np.cos(13 * t)
        draw.line(list(zip(xs.tolist(), y.tolist())), "#25849a", 3)
    text(centre, 1024, "450 mL", 78, PAPER, 2)
    text(centre, 1093, "STILL   /   15.2 FL OZ", 28, "#bde4e6", 4)
    stripe(LABEL - 31, 5, SUN)
    stripe(LABEL - 26, 26, TEAL)

    # Back-of-bottle typography, mineral panel, batch print and bar code.
    for x, heading, subtitle, rows in (
        (
            690,
            "SPRING  No. 07",
            "MINERAL CONTENT   /   mg per litre",
            (("Calcium", "34.0"), ("Magnesium", "8.2"), ("Potassium", "1.5"), ("Sodium", "3.1")),
        ),
        (
            width - 690,
            "NUTRITION",
            "PER BOTTLE   /   450 mL",
            (("Calories", "0"), ("Total Fat", "0 g"), ("Carbohydrate", "0 g"), ("Protein", "0 g")),
        ),
    ):
        text(x, 57, "ALTA   /   STILL", 34, PAPER, 8)
        text(x, 202, heading, 56, NAVY, 3)
        draw.line((x - 315, 278, x + 315, 278), TEAL, 6)
        text(x, 344, subtitle, 32, TEAL)
        for j, (item, value) in enumerate(rows):
            y = 420 + j * 65
            draw.line((x - 315, y + 33, x + 315, y + 33), TEAL, 2)
            text(x - 160, y, item, 33)
            text(x + 235, y, value, 33)
        text(x, 1065, "PET  01   /   PLEASE RECYCLE", 33, PAPER, 4)
    x = 188
    draw.rectangle((x - 142, 200, x + 142, 960), PAPER)
    for i in range(0, 490, 7):
        if rng.random() > 0.4:
            draw.rectangle((x - 105, 255 + i, x + 105, 255 + i + rng.integers(2, 8)), NAVY)
    text(x, 832, "07  450  01", 29)
    text(x, 900, "L 26 A  17:04", 26, TEAL)

    text(width - 175, 272, "PET", 63)
    text(width - 175, 355, "01", 56, TEAL)
    for i, line in enumerate(("KEEP COOL", "AND OUT OF", "SUNLIGHT")):
        text(width - 180, 480 + i * 46, line, 32)

    # A lid stamp with actual counter-clockwise opening direction.
    r = (ATLAS[1] - LABEL) // 2
    draw.rectangle((0, LABEL, width, ATLAS[1]), "#125f86")
    draw.ellipse((62, LABEL + 62, 2 * r - 62, LABEL + 2 * r - 62), outline="#4e92a9", width=7)
    draw.arc((115, LABEL + 115, 2 * r - 115, LABEL + 2 * r - 115), 194, 347, PAPER, 12)
    draw.polygon([(107, LABEL + 386), (110, LABEL + 302), (170, LABEL + 328)], PAPER)
    peak(r - 127, LABEL + 248, 254, PAPER)
    text(r, LABEL + 604, "O P E N", 48, PAPER, 4)
    atlas.paste(bottle_tint(), (TILE, LABEL))
    return atlas
