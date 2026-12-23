"""A reading desk at closing time. Build after open_book, with usd-core 24.5 (mm)."""

from book_art import AQUA, BLUE, EMBER, GOLD, NAVY, PAPER, Print
from build_bun_weighing import slab
from build_precision_weighing import MODELS, box, mm, physx, rigid, xform
from pxr import Gf, Usd, UsdGeom


def binding(root, atlas):
    """Two smaller cloth-bound volumes, each printed on a different subject."""
    cloth = (0.025, 0.18, 0.17) if atlas else (0.47, 0.042, 0.032)
    for i, z in enumerate((-26, 26)):
        slab(root, "board_" + str(i), (0, 0, z), (150, 160, 4), 4, cloth, 0.6)
    slab(root, "pages", (1, 0, 0), (142, 155, 48), 2, PAPER, 0.5)
    slab(root, "spine", (-70.5, 0, 0), (9, 160, 55.8), 4, cloth)
    for i, y in enumerate((-67, -62, 62, 67)):
        box(root, f"band_{i}", (-75, y, 0), (0.25, 2, 51), GOLD)
    ink = Print(28.05)
    for x in (-56, 61):
        ink.bar(GOLD, x, -68, 1, 136)
    for y in (-68, 67):
        ink.bar(GOLD, -56, y, 117, 1)
    if atlas:
        ink.disc(BLUE, 3, 0, 44)
        ink.z += 0.03
        for r in (18, 34, 44):
            ink.ring(AQUA, 3, 0, r, 44, 1.5)
            ink.ring(GOLD, 3, 0, 44, r, 1.0)
    else:
        ink.disc(GOLD, 16, 24, 23)
        ink.z += 0.03
        for x, y, tint in ((-45, 10, NAVY), (-19, 26, EMBER), (2, 6, NAVY)):
            ink.polygon(tint, [(x, -30), (x + 25, y), (x + 50, -30)])
            ink.z += 0.03
        ink.bar(PAPER, -45, -38, 97, 3)
    ink.write(root, "jacket")


def turn(axis, degrees):
    return Gf.Quatf(Gf.Rotation(Gf.Vec3d(*axis), degrees).GetQuat())


def main():
    # Keep the real spine, collision geometry, mass and illustration of the reading task.
    for visual in (True, False):
        suffix = ".usdc" if visual else "_physics.usdc"
        stage = Usd.Stage.Open(str(MODELS / ("open_book" + suffix)))
        prefix = "/World/Objects/" if visual else "/"
        shelf = stage.GetPrimAtPath("/World/Shelf" if visual else "/Shelf")
        shelf.GetAttribute("xformOp:translate").Set(mm((0, 550, 822.5)))
        shelf.GetAttribute("xformOp:orient").Set(Gf.Quatf(1))
        for name, x, degrees in (("book", 75, 0), ("cover", -75, -180)):
            half = stage.GetPrimAtPath(prefix + name)
            half.GetAttribute("xformOp:translate").Set(mm((x, 314, 910.7)))
            half.GetAttribute("xformOp:orient").Set(turn((0, 1, 0), degrees))
        for name, x, y, yaw in (("atlas", -177, 346, 3), ("alpine", 124, 324, -5)):
            root = xform(stage, prefix + name, (x, y, 850.6))
            UsdGeom.Xformable(root).AddOrientOp().Set(turn((0, 0, 1), yaw))
            if visual:
                binding(root, name == "atlas")
            else:
                rigid(root, 0.185)
                physx(root, "ContactReport", "threshold", 0)
                box(root, "block", (0, 0, 0), (150, 160, 56), None)
        stage.GetRootLayer().Export(str(MODELS / ("desk_books" + suffix)))


if __name__ == "__main__":
    main()
