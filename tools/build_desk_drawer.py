"""A walnut desk cabinet, sliding stationery tray and loose contents. Units in mm."""

import numpy as np
from build_common import MODELS
from build_desk_stationery import TEXTURES, Assembly, layers, materials, save, turned, wall, wrap
from build_open_stapler import FINISH, bed, cover, magazine, plate, rod
from PIL import Image, ImageDraw, ImageFont
from pxr import Usd, UsdGeom, UsdPhysics
from scipy.ndimage import gaussian_filter

FRONT = (0, 560, 840)
WOOD = "desk_drawer_walnut.png"
PAPER = "desk_drawer_paper.png"
SLEEVE = "desk_drawer_sleeve.png"


def artwork():
    rng = np.random.default_rng(43)
    y, x = np.mgrid[:640, :1280] / 640

    def noise(shape, blur):
        data = gaussian_filter(rng.normal(size=shape), blur, mode="wrap")
        return data / np.std(data)

    # The long grain follows each board. Fine pores cut across the annual rings.
    drift = y + 0.012 * noise(y.shape, (35, 90)) + 0.006 * np.sin(x * 4 + y * 26)
    grain = np.sin(230 * drift + 0.6 * noise(x.shape, (4, 39)))
    tone = 1 + 0.075 * noise(x.shape, (3, 49)) + 0.034 * noise(x.shape, (0.4, 7))
    tone += 0.11 * noise(x.shape, (20, 145)) + 0.04 * grain - 0.10 * (grain > 0.96)
    rgb = np.clip(tone[:, :, None] * [153, 97, 65], 0, 255)
    Image.fromarray(rgb.astype("uint8")).save(TEXTURES / WOOD)

    # A crumpled page with blue ruling, fibres, and sharp changes in crease direction.
    y, x = np.mgrid[:384, :1024]
    folds = noise(x.shape, (12, 17)) + 0.32 * noise(x.shape, (5, 6))
    shade = 1 - 0.19 * np.exp(-14 * np.abs(folds)) + 0.021 * noise(x.shape, 0.35)
    rgb = shade[:, :, None] * [244, 239, 224]
    rgb[(y + 9 * folds) % 41 < 2] *= [0.54, 0.72, 0.85]
    rgb[(x + 6 * folds) % 461 < 2] *= [0.92, 0.56, 0.6]
    Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")).save(TEXTURES / PAPER)

    sleeve = Image.new("RGB", (540, 600), (26, 83, 151))
    print_area = ImageDraw.Draw(sleeve)
    for i in range(3):
        print_area.rectangle((0, 463 + i * 26, 540, 474 + i * 26), fill="ivory")
    print_area.text((56, 83), "ERASER", "ivory", font=ImageFont.load_default(101))
    print_area.text((64, 212), "SOFT   /   WHITE", "ivory", font=ImageFont.load_default(45))
    print_area.rounded_rectangle((62, 315, 169, 397), radius=14, fill="ivory")
    print_area.text((79, 325), "2B", (26, 83, 151), font=ImageFont.load_default(58))
    sleeve.save(TEXTURES / SLEEVE)


def board_uv(points, normals):
    u = np.where(abs(normals[:, :1]) > 0.7, points[:, :, 1], points[:, :, 0])
    v = np.where(abs(normals[:, 2:3]) > 0.7, points[:, :, 1] - 114, points[:, :, 2] - 37)
    return np.stack((0.5 + u / 512, 0.5 + v / 256), axis=-1)


def board(body, name, center, size, tint="walnut", radius=3, bevel=1.25):
    a, b, h = size
    points = plate(-a / 2, a / 2, b, -h / 2, h / 2, radius, bevel)
    body.part(name, tint, points + center, uv=board_uv if tint == "walnut" else None)


def cabinet(stages, palette):
    case = Assembly(stages, palette, "Cabinet", FRONT, fixed=True)
    board(case, "bottom", (0, 114, -11.5), (332, 222, 12), "graphite", 8)
    board(case, "top", (0, 114, 90), (334, 224, 16), radius=9, bevel=2.3)
    board(case, "back", (0, 219, 38.25), (308, 12, 87.5))
    for sign, name in ((-1, "left"), (1, "right")):
        board(case, name, (sign * 160, 114, 38.25), (12, 222, 87.5), radius=4)
        board(case, name + "_rail", (sign * 147, 114, 80), (14, 222, 4), "satin")
    tray = Assembly(stages, palette, "drawer", FRONT)
    board(tray, "floor", (0, 104.5, 0), (300, 191, 8), "felt")
    board(tray, "fascia", (0, 3, 35), (303, 12, 78), "lacquer", 4, 2.1)
    board(tray, "rear", (0, 196, 29), (300, 8, 50))
    board(tray, "divider", (0, 100.5, 18), (6, 183, 28), radius=2)

    def pin(name, material, x, low, high, radius):
        tray.part(name, material, rod((x, low, 54), (x, high, 54), radius, 30))

    for sign, name in ((-1, "left"), (1, "right")):
        board(tray, name, (sign * 146, 100.5, 26), (8, 183, 44))
        x = sign * 60
        pin(name + "_flange", "satin", x, -6.5, -3, 15.5)
        pin(name + "_boss", "brass", x, -10, -6.5, 8.9)
        pin(name + "_post", "brass", x, -62, -10, 5.75)
        for side, suffix in ((-1, "a"), (1, "b")):
            dx = side * 12.1
            pin(name + "_screw_" + suffix, "steel", x + dx, -7.35, -6.5, 2.17)
            board(
                tray,
                name + "_slot_" + suffix,
                (x + dx, -7.42, 54),
                (2.7, 0.14, 0.42),
                "ink",
                0.06,
                0.025,
            )
    # Lower the rolled pull below the spare fingers. The index hooks its back face.
    board(tray, "handle", (0, -70, 54), (137, 16, 14), "brass", 6, 3.2)
    tray.weigh(0.52)
    rail = UsdPhysics.PrismaticJoint.Define(stages[1], "/slide")
    rail.CreateBody0Rel().SetTargets(["/Cabinet"])
    rail.CreateBody1Rel().SetTargets(["/drawer"])
    rail.CreateAxisAttr("Y")
    rail.CreateLowerLimitAttr(-0.18)
    rail.CreateUpperLimitAttr(0)
    drive = UsdPhysics.DriveAPI.Apply(rail.GetPrim(), "linear")
    drive.CreateStiffnessAttr(0)
    drive.CreateDampingAttr(9)


def stationery(stages, palette):
    eraser = Assembly(stages, palette, "eraser", (-221, 391, 837), -11)

    def sleeve_uv(points, normals):
        x, y, z = points.transpose(2, 0, 1)
        v = np.where(abs(normals[:, 2:3]) > 0.7, y / 46, z / 28)
        return np.stack(((x + 26) / 42, 0.5 + v), axis=-1)

    board(eraser, "left", (-31.25, 0, 0), (10.5, 46, 28), "ivory", 4)
    eraser.part("wrapper", "sleeve", plate(-26, 16, 46.2, -14, 14, 1.1, 0.65), uv=sleeve_uv)
    board(eraser, "right", (26.25, 0, 0), (20.5, 46, 28), "ivory", 4)
    eraser.weigh(0.046)
    # Use the same sheet-metal parts and mouldings as Open Stapler at pocket scale.
    # The assembled pocket stapler is carried as one rigid item, 110 x 46 x 52 mm.
    tool = Assembly(stages, palette, "pocket_stapler", (244, 493, 849), 8)
    for section, parts in (("bed", bed()), ("channel", magazine()), ("lever", cover())):
        for name, key, points in parts:
            width = 34.8 if name in ("shell", "apron", "palm") else 39
            vertices = points * [-110 / 154, 46 / width, 52 / 56.2] - [0, 0, 26]
            tool.part(f"{section}_{name}", "coral" if name == "shell" else key, vertices)
    tool.weigh(0.113)


def waste(stages, palette):
    paper = Assembly(stages, palette, "paper_ball_2", (125, 385, 845), 20)
    scan = Usd.Stage.Open(str(MODELS / "crumpled_paper_ball.usdc"))
    mesh = next(UsdGeom.Mesh(p) for p in scan.Traverse() if p.IsA(UsdGeom.Mesh))
    points = np.array(mesh.GetPointsAttr().Get()) * 1000
    paper.part("folds", "paper", points, uv=wrap(-25, 25))
    paper.weigh(0.018)
    # A wide desk waste pot leaves room to lower the paper all the way to the base.
    pot = Assembly(stages, palette, "desktop_canister", (435, 455, 822.6))
    pot.part("sole", "rubber", turned((0, 86), (3, 86)), radial=True)
    pot.part("floor", "graphite", turned((3, 91), (6, 95), (18, 95)), radial=True)
    for name, key, profile in (
        ("band", "brass", ((18, 95, 89), (20, 95, 89))),
        ("wall", "lacquer", ((20, 95, 89), (88, 95, 89))),
        ("lip", "satin", ((88, 95, 89), (91, 95, 89), (92, 94, 90))),
    ):
        for i, sector in enumerate(wall(*profile)):
            pot.part(f"{name}_{i}", key, sector, radial=True)
    pot.weigh(0.65)


def main():
    artwork()
    stages = layers()
    palette = materials(
        *stages,
        {
            **FINISH,
            "coral": ((0.69, 0.093, 0.033), 0.18, 0.31, 0.90, 0.80),
            "walnut": ((0.3, 0.15, 0.08), 0.02, 0.42, 0.55, 0.45, WOOD),
            "lacquer": ((0.014, 0.102, 0.11), 0.23, 0.32, 0.6, 0.5),
            "brass": ((0.72, 0.44, 0.17), 0.87, 0.28, 0.50, 0.40),
            "felt": ((0.026, 0.068, 0.077), 0.0, 0.84, 0.8, 0.7),
            "ivory": ((0.91, 0.87, 0.78), 0.0, 0.74, 0.95, 0.85),
            "sleeve": ((0.04, 0.18, 0.52), 0.0, 0.57, 0.87, 0.77, SLEEVE),
            "paper": ((0.89, 0.88, 0.79), 0.0, 0.88, 0.8, 0.70, PAPER),
        },
    )
    cabinet(stages, palette)
    stationery(stages, palette)
    waste(stages, palette)
    save(*stages, "desk_drawer")


if __name__ == "__main__":
    main()
