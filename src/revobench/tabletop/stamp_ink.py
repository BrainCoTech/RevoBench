"""A contact print on the scanned notebook. All lengths here are millimetres."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COVER = 22.76
PAGE_MM = np.array([204, 156])
PX = 6  # texels per mm
PAGE_SIZE = tuple(PAGE_MM * PX)
RADIUS = 30
MIN_FORCE_N = 0.05
MAX_TILT_DEG = 3
CONTACT_MM = 0.25  # one contact offset above the nominal paper surface
INK_RGB = (174, 21, 38)


def pixels(xy):
    """The reader looks from +Y. Right on paper is -X and up is -Y."""
    return (PAGE_MM / 2 + np.asarray(xy) * [-1, 1]) * PX


@lru_cache(maxsize=1)
def die():
    """Single positive artwork for both the yielding rubber sole and its print."""
    # Draw at twice the resolution of the paper, in the reader's orientation.
    scale = 2 * PX
    side = 2 * RADIUS * scale
    image = Image.new("L", (side, side))
    draw = ImageDraw.Draw(image)

    def point(x, y):
        return (round((RADIUS + x) * scale), round((RADIUS + y) * scale))

    for r, width in ((27, 1.9), (23.6, 0.65)):
        draw.ellipse([point(-r, -r), point(r, r)], outline=255, width=round(width * scale))
    draw.polygon([point(0, -22), point(-4, -17), point(4, -17)], fill=255)
    draw.polygon(
        [point(x, y) for x, y in [(-14, -4), (-11, -7), (-4, -1), (10, -15), (14, -12), (-4, 6)]],
        fill=255,
    )
    draw.text(
        point(0, 11), "APPROVED", font=ImageFont.load_default(size=6 * scale),
        anchor="mm", fill=255, stroke_width=2,
    )
    for x in (-6, 0, 6):
        draw.ellipse([point(x - 1.3, 16.7), point(x + 1.3, 19.3)], fill=255)
    return image


class Ink:
    """Accumulate the union of wet die footprints, including off-target contacts."""

    def __init__(self):
        self.mask = np.zeros(PAGE_SIZE[::-1], np.uint8)
        self.dirty = False

    def transfer(self, center, rotation, normal_n):
        """Inverse-project paper texels onto the measured sole plane at z=0."""
        if not normal_n >= MIN_FORCE_N or rotation[2, 2] < np.cos(np.deg2rad(MAX_TILT_DEG)):
            return
        origin = pixels(center[:2])
        extent = RADIUS * PX
        x, y = np.maximum(0, np.floor(origin - extent).astype(int))
        right, bottom = np.minimum(PAGE_SIZE, np.ceil(origin + extent).astype(int))
        if x >= right or y >= bottom:
            return
        # Convert from reader coordinates to book XY, then invert the
        # orthographic projection of the two in-plane axes of the stamp.
        inverse = np.linalg.inv(rotation[:2, :2]) * [-1, 1]
        delta = [x, y] - origin
        slope = rotation[2, :2] @ inverse / PX
        gap = (
            center[2] - COVER
            + slope[0] * (delta[0] + np.arange(right - x) + 0.5)
            + slope[1] * (delta[1] + np.arange(bottom - y)[:, None] + 0.5)
        )
        if gap.min() > CONTACT_MM:
            return
        # The same mapping samples the die art in its own reader frame.
        matrix = inverse * [[-2], [2]]
        affine = np.column_stack((matrix, matrix @ delta + 2 * extent))
        print_mask = die().transform(
            (right - x, bottom - y), Image.Transform.AFFINE, affine.ravel(),
            resample=Image.Resampling.BILINEAR,
        )
        patch = self.mask[y:bottom, x:right]
        ink = np.where(gap <= CONTACT_MM, np.asarray(print_mask), 0)
        if np.any(ink > patch):
            np.maximum(patch, ink, out=patch)
            self.dirty = True

    def page(self):
        """Composite onto a fresh copy so the packaged blank sheet stays pristine."""
        path = Path(__file__).parents[1] / "textures/proposal_50_stamp_notebook_page.png"
        with Image.open(path) as blank:
            page = blank.convert("RGBA")
        page.paste(INK_RGB + (255,), (0, 0, *PAGE_SIZE), Image.fromarray(self.mask))
        return page
