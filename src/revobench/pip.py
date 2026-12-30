"""Viewer camera recipes. Kit and USD are only needed when authoring the cameras."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import dist

Point = tuple[float, float, float]
StageMatch = str | Callable[[str], bool]
PIP_CAMERA = "/World/__RevoBenchPiPCamera"
MAIN_CAMERA = "/World/FullArm"


@dataclass(frozen=True)
class CameraView:
    eye: Point
    target: Point
    focal_length: float = 22.0


@dataclass(frozen=True)
class PipSpec:
    label: str
    view: CameraView | None = None
    camera_path: str = "/World/Detail"
    active_stages: tuple[StageMatch, ...] | None = None
    main_view: CameraView | None = None
    main_focal_length: float | None = None
    stage_views: Mapping[str, CameraView] | None = None
    pullback: float = 0.0


def perspective_view(spec, settings):
    """Keep the native Perspective ray, backing up only by the calibrated clearance."""
    if spec.main_view is not None:
        return spec.main_view
    eye, target = tuple(settings["position"]), tuple(settings["target"])
    if spec.pullback:
        scale = spec.pullback / dist(eye, target)
        eye = tuple(a + (a - b) * scale for a, b in zip(eye, target, strict=True))
    return CameraView(eye, target)


def pip_view(spec, status_text):
    """The first matching phase wins. The main camera is independent of phase."""
    if spec.stage_views:
        for phase, view in spec.stage_views.items():
            if phase.casefold() in status_text.casefold():
                return view
    return spec.view


def should_show_pip(spec, *, enabled, running, status_text, mode="manual"):
    """Only adaptive recordings follow the Skills clock and optional stage filters."""
    if mode not in ("off", "manual", "on", "always", "adaptive"):
        raise ValueError(f"Unknown PiP mode: {mode}")
    if not enabled or mode == "off":
        return False
    if mode != "adaptive":
        return True
    if not running or spec.active_stages is None:
        return running
    return any(
        match(status_text) if callable(match) else match.casefold() in status_text.casefold()
        for match in spec.active_stages
    )


def camera_transform(view):
    """USD cameras look down their local -Z axis in our Z-up studio."""
    from pxr import Gf

    return (
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*view.eye), Gf.Vec3d(*view.target), Gf.Vec3d.ZAxis())
        .GetInverse()
    )


def has_camera(stage, spec):
    if spec.view is not None:
        return True
    source = stage.GetPrimAtPath(spec.camera_path)
    # Kit sometimes keeps an empty Camera prim after replacing scene layers.
    return bool(
        source and source.GetTypeName() == "Camera" and source.GetAttribute("xformOpOrder").Get()
    )


def author_camera(stage, layer, spec, *, main=False):
    """Author a private camera, leaving both the source camera and motion layer intact."""
    from pxr import Gf, Usd, UsdGeom

    if not layer.anonymous or layer.identifier not in stage.GetSessionLayer().subLayerPaths:
        raise ValueError("Viewer cameras require an anonymous session sublayer")
    path = MAIN_CAMERA if main else PIP_CAMERA
    view = spec.main_view if main else spec.view
    if view is not None:
        transform = camera_transform(view)
        focal, aperture = view.focal_length, 24.0
    else:
        source = UsdGeom.Camera.Get(stage, "/OmniverseKit_Persp" if main else spec.camera_path)
        if not source or not source.GetOrderedXformOps():
            raise ValueError(f"No calibrated camera for {spec.label}")
        transform = source.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        focal = source.GetFocalLengthAttr().Get()
        aperture = source.GetHorizontalApertureAttr().Get()
    if main and spec.main_focal_length is not None:
        focal = spec.main_focal_length
    with Usd.EditContext(stage, layer):
        camera = UsdGeom.Camera.Define(stage, path)
        camera.MakeMatrixXform().Set(transform)
        camera.CreateFocalLengthAttr().Set(focal)
        camera.CreateHorizontalApertureAttr().Set(aperture)
        camera.CreateVerticalApertureAttr().Set(aperture * 5 / 8)
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(0.005, 500))
    return path


CUP = PipSpec(
    "Hook seating",
    CameraView((-0.22, 0.87, 1.18), (0.045, 0.47, 1.105), 32),
    active_stages=(
        "Carrying cup",
        "Aligning",
        "Inserting",
        "Lowering onto branch",
        "Seating",
        "Opening grip",
        "Checking support",
    ),
)

# The right forearm crosses the grip view during the two twists. Look below
# it and past the steam wand for just those phases.
BAYONET = CameraView((-0.26, 0.39, 1.03), (0.035, 0.548, 1.055), 25)

# Pullbacks are metres along the original Perspective ray. Allow for heads,
# arms and task objects clipped by the frame or covered by the inset.
PIP_SPECS = {
    # Operator-side view of the lock dots, lowered basket and supporting fingers.
    "coffee_handle_turn": PipSpec(
        "Bayonet & spouts",
        CameraView((0.257, 0.106, 1.219), (0.054, 0.464, 1.052), 20.0),
        stage_views={"Unlocking": BAYONET, "Locking": BAYONET},
        active_stages=(
            "Grasping",
            "Unlocking",
            "Lowering",
            "Aligning",
            "Inserting",
            "Locking",
            "Releasing",
        ),
    ),
    "lift_carton": PipSpec(
        "Side grip",
        CameraView((0.681, 0.578, 1.126), (0.19, 0.441, 0.993), 24),
        active_stages=("Lowering hands", "Gripping", "Lifting", "Carrying", "Placing", "Releasing"),
    ),
    "proposal_55_roller_sponge": PipSpec(
        "Sponge compression",
        CameraView((0.28, 0.58, 0.838), (0.023, 0.485, 0.84), 40),
        pullback=1.28,
        active_stages=(
            "Lower onto sponge",
            "/  Load",
            "Adjust",
            "Roll forward",
            "Reverse",
            "Roll back",
            "Hold",
            "Cup",
        ),
    ),
    "insert_peg": PipSpec(
        "Socket clearance",
        CameraView((-0.235, 0.83, 1.008), (-0.097, 0.434, 0.943), 39),
        active_stages=("Turning", "Aligning", "Steadying", "Inserting", "Seating", "Releasing"),
    ),
    "stack_blocks": PipSpec(
        "Thumb & stripe",
        CameraView((-0.109, 0.939, 1.119), (0.083, 0.577, 0.903), 32),
    ),
    "desk_glasses": PipSpec(
        "Hinges & case",
        CameraView((0.42, 0.69, 1.053), (0.0, 0.48, 0.862), 24),
    ),
    "power_drill": PipSpec(
        "55 mm gauge",
        CameraView((-0.123, 0.994, 0.974), (-0.06, 0.57, 0.882), 43),
        active_stages=("Align  /", "Clearing gauge"),
    ),
    "pull_jenga_block": PipSpec(
        "Loose block",
        CameraView((-0.22, 0.935, 1.018), (-0.042, 0.52, 0.911), 32),
        active_stages=("Probe", "Extract", "Pushing", "Pulling"),
    ),
    "desk_cup": CUP,
    "insert_pen": PipSpec(
        "Caddy slot",
        CameraView((0.057, 0.321, 1.16), (0.218, 0.489, 0.92), 37),
        active_stages=(
            "Approach",
            "Upright",
            "Align",
            "Entry",
            "/  Insert",
            "In slot",
            "Release",
            "Let go",
        ),
    ),
    "lift_kettle_lid": PipSpec(
        "Rim & tab",
        CameraView((0.263, 0.532, 1.06), (0.019, 0.601, 0.982), 32),
    ),
    "plug_charger": PipSpec(
        "Plug blades",
        CameraView((-0.044, 0.265, 0.961), (-0.014, 0.541, 0.928), 32),
        active_stages=("Carrying", "Aligning", "Inserting", "Releasing", "Withdrawing"),
    ),
    "open_stapler": PipSpec(
        "Magazine refill",
        CameraView((-0.109, 0.836, 1.206), (0.013, 0.575, 0.856), 36),
    ),
    "kitchen": PipSpec(
        "Wok scoop",
        CameraView((-0.088, 0.546, 1.288), (-0.076, 0.503, 0.852), 25),
        active_stages=("over rim", "Scooping", "Lifting", "wall"),
    ),
    "rotate_knob": PipSpec(
        "Dial pointer",
        CameraView((-0.527, 0.534, 1.079), (-0.026, 0.585, 0.974), 33),
    ),
    "proposal_05_erase_board": PipSpec(
        "Chalk marks",
        CameraView((-0.123, 0.381, 0.95), (0.0, 0.735, 0.985), 22),
        pullback=2.33,
        active_stages=("Approach", "Seat", "Wipe", "Lift off", "Carry"),
    ),
    "proposal_50_stamp_notebook": PipSpec(
        "Ink imprint",
        CameraView((0.07, 0.485, 1.319), (0.093, 0.5, 0.846), 42),
        pullback=1.9,
        active_stages=(
            "Align",
            "Lower 1",
            "Lower 2",
            "Press",
            "Dwell",
            "Lift 1",
            "Lift 2",
            "Return stamp",
        ),
    ),
    "pen_spin": PipSpec(
        "Palm & fingers",
        CameraView((0.054, 0.655, 1.515), (0.114, 0.534, 1.066), 26),
    ),
    "cube_reorient": PipSpec(
        "In-hand rotation",
        CameraView((0.069, 0.665, 1.435), (0.157, 0.51, 1.06), 25),
        pullback=0.51,
    ),
    "type_text": PipSpec(
        "Key presses",
        CameraView((0.035, 0.256, 1.385), (0.02, 0.416, 0.854), 29),
        pullback=0.55,
    ),
    "desk_books": PipSpec(
        "Shelf placement",
        CameraView((-0.303, 1.147, 1.237), (0.0, 0.544, 0.942), 25),
        pullback=0.66,
        active_stages=("Carrying", "Lowering", "Releasing", "Withdrawing"),
    ),
    "open_book": PipSpec(
        "Cover & spine",
        CameraView((-0.343, 0.659, 1.206), (-0.011, 0.365, 0.904), 25),
        pullback=0.66,
        active_stages=("Set Down", "Open  /"),
    ),
    "make_burger": PipSpec(
        "Layer placement",
        CameraView((-0.22, 0.817, 1.018), (0.0, 0.505, 0.908), 34),
        pullback=1.15,
        active_stages=("Carry", "Lower", "Steady", "Level", "Hold", "Release"),
    ),
    "proposal_91_loaded_skillet_support": PipSpec(
        "Rim support",
        CameraView((-0.56, 0.91, 1.07), (-0.194, 0.484, 0.912), 28),
        pullback=0.55,
    ),
    "proposal_27_reindex_tubes": PipSpec(
        "Tube slots",
        CameraView((0.196, 0.803, 1.32), (0.153, 0.543, 0.938), 30),
        pullback=1.95,
    ),
    "proposal_72_cup_to_cup_ball": PipSpec(
        "Rim transfer",
        CameraView((0.42, 0.8, 1.232), (0.024, 0.48, 1.04), 33),
        pullback=1.06,
        active_stages=("Bring rims", "/  Pour", "Catch", "Right the cups"),
    ),
    "proposal_76_utensil_safe_handover": PipSpec(
        "Handle transfer",
        CameraView((0.07, 0.87, 0.968), (0.005, 0.45, 0.959), 31),
        pullback=1.41,
        active_stages=(
            "Offer",
            "Align left",
            "Take hold",
            "Share load",
            "Release right",
            "Clear blade",
        ),
    ),
    "desk_drawer": PipSpec(
        "Drawer contents",
        CameraView((0.42, 0.124, 1.429), (0.0, 0.486, 0.894), 28),
        pullback=1.17,
    ),
    "desk_organization": PipSpec(
        "Desk surface",
        CameraView((-0.397, 1.113, 1.386), (0.0, 0.438, 0.9), 23),
        pullback=0.66,
    ),
    "desk_pens": PipSpec(
        "Pen caddy",
        CameraView((-0.128, 0.789, 1.113), (0.192, 0.537, 0.941), 29),
        pullback=1.08,
        active_stages=("Carry", "Steady", "Center", "Insert", "Release"),
    ),
    "carry_dutch_oven": PipSpec(
        "Handle grip",
        CameraView((-0.49, 1.086, 1.183), (-0.089, 0.535, 0.989), 25),
    ),
    "wooden_labyrinth": PipSpec(
        "Marble path",
        CameraView((0.031, 0.591, 1.53), (0.0, 0.47, 0.923), 32),
    ),
    "dj_turntable": PipSpec(
        "Vinyl & pads",
        CameraView((0.002, 0.698, 1.464), (0.0, 0.43, 0.889), 26),
    ),
    "hammer": PipSpec(
        "Nail head",
        CameraView((-0.354, 0.792, 1.068), (-0.12, 0.47, 0.996), 29),
        active_stages=("Aiming", "Striking", "Checking impact", "Retracting"),
    ),
    "fasten_screw": PipSpec(
        "Bit & screw",
        CameraView((-0.173, 0.747, 1.021), (0.06, 0.52, 0.917), 37),
        active_stages=("Fasten",),
    ),
    "fridge_drinks": PipSpec(
        "Bottle grip",
        CameraView((0.322, 0.067, 1.409), (0.04, 0.54, 1.01), 23),
        pullback=0.75,
    ),
    "bakery_tongs": PipSpec(
        "Loaf & tong jaws",
        CameraView((-0.39, 0.872, 1.025), (0.008, 0.529, 0.9), 29),
        pullback=1.2,
    ),
    "bun_weighing": PipSpec(
        "Scale pan",
        CameraView((-0.476, 0.884, 1.16), (-0.102, 0.51, 0.923), 27),
        pullback=1.23,
    ),
    "double_dice_reorient": PipSpec(
        "Finger placement",
        CameraView((-0.184, 0.97, 1.648), (0.0, 0.464, 1.19), 20),
        pullback=1.36,
    ),
    "fruit_basket": PipSpec(
        "Basket rim",
        CameraView((-0.395, 0.913, 1.121), (0.0, 0.512, 0.927), 29),
        pullback=0.9,
    ),
    "coin_roll": PipSpec(
        "Finger roll",
        CameraView((-0.309, 0.907, 1.309), (-0.034, 0.516, 1.103), 21),
        pullback=1.28,
    ),
    "assembly_bench": PipSpec(
        "Fixture alignment",
        CameraView((0.074, 0.683, 1.583), (0.0, 0.535, 0.863), 24),
        pullback=0.34,
        stage_views={
            "Thread Nut": CameraView((-0.435, 0.841, 1.082), (-0.205, 0.55, 0.863), 32),
            "Mesh Gear": CameraView((0.061, 0.52, 1.396), (0.0, 0.557, 0.854), 35),
            "Insert Plug": CameraView((0.536, 0.748, 0.994), (0.2, 0.548, 0.884), 31),
        },
    ),
    "beanbag_toss": PipSpec(
        "Catch & release",
        CameraView((-0.47, 1.116, 1.662), (0.0, 0.503, 1.204), 20),
        pullback=0.36,
    ),
    "folder_store_pen": PipSpec(
        "Folder pocket",
        CameraView((-0.067, 0.589, 1.489), (0.016, 0.484, 0.884), 30),
    ),
    "insert_pipette": PipSpec(
        "Tip clearance",
        CameraView((-0.42, 0.73, 1.02), (-0.076, 0.55, 0.947), 36),
    ),
    "install_dimm_power_on": PipSpec(
        "DIMM socket",
        CameraView((-0.157, 0.5, 1.402), (0.0, 0.5, 0.912), 36),
        stage_views={"Power On": CameraView((0.059, 0.802, 1.154), (0.078, 0.608, 0.916), 32)},
    ),
    "lift_bucket": PipSpec(
        "Handle clearance",
        CameraView((-0.389, 0.942, 1.309), (0.006, 0.51, 1.105), 24),
    ),
    "lift_pot_lid": PipSpec(
        "Lid & rim",
        CameraView((-0.38, 0.839, 1.077), (0.0, 0.592, 1.046), 27),
    ),
    "open_fridge": PipSpec(
        "Door handle",
        CameraView((-0.299, -0.196, 1.666), (0.169, 0.516, 1.102), 26),
        pullback=0.6,
    ),
    "solve_burr_puzzle": PipSpec(
        "Key clearance",
        CameraView((-0.28, 0.715, 1.169), (-0.058, 0.496, 0.9), 39),
    ),
    "sop_lab_pipetting": PipSpec(
        "Vial & tube",
        CameraView((-0.363, 0.91, 1.042), (-0.07, 0.563, 0.957), 31),
        stage_views={
            "Aspirate": CameraView((-0.321, 0.913, 1.052), (-0.14, 0.63, 0.953), 44),
            "Dispense": CameraView((-0.15, 0.781, 1.041), (0.02, 0.49, 0.957), 46),
        },
    ),
    "swap_dslr_lens": PipSpec(
        "Lens mount",
        CameraView((-0.316, 0.737, 1.063), (-0.062, 0.464, 0.918), 34),
    ),
    "slide_utility_knife": PipSpec(
        "Slider travel",
        CameraView((0.282, 0.76, 1.091), (0.0, 0.607, 0.854), 38),
        pullback=1.76,
    ),
    "daily_tabletop_scrub_cup_interior": PipSpec(
        "Inside the mug",
        CameraView((0.074, 0.562, 1.324), (-0.129, 0.54, 0.906), 36),
        pullback=1.56,
    ),
    "daily_tabletop_sweep_waste_into_dustpan": PipSpec(
        "Dustpan lip",
        CameraView((0.276, 0.879, 0.959), (-0.045, 0.515, 0.852), 31),
        pullback=1.56,
    ),
    "daily_tabletop_unscrew_bottle_cap": PipSpec(
        "Cap release",
        CameraView((-0.219, 0.718, 1.123), (0.035, 0.46, 1.045), 40),
        pullback=0.81,
    ),
    "proposal_07_turn_bread": PipSpec(
        "Spatula edge",
        CameraView((0.274, 1.052, 0.982), (0.02, 0.639, 0.887), 35),
        pullback=1.42,
    ),
    "proposal_16_extract_brushpen": PipSpec(
        "Book clearance",
        CameraView((-0.271, 0.819, 0.966), (-0.016, 0.469, 0.861), 31),
        pullback=1.47,
    ),
    "proposal_24_pack_tetris": PipSpec(
        "Frame fit",
        CameraView((0.053, 0.486, 1.383), (0.0, 0.5, 0.857), 33),
        pullback=1.49,
    ),
    "proposal_28_extract_l_piece": PipSpec(
        "Corner clearance",
        CameraView((0.394, 0.812, 1.028), (0.15, 0.487, 0.859), 29),
        pullback=1.85,
    ),
    "proposal_31_bottom_book": PipSpec(
        "Stack clearance",
        CameraView((-0.36, 0.83, 0.906), (-0.05, 0.456, 0.88), 37),
        pullback=1.22,
    ),
    "proposal_38_two_bottles_one_grasp": PipSpec(
        "Shared grip",
        CameraView((0.403, 0.934, 1.102), (0.139, 0.488, 0.91), 27),
        pullback=1.95,
    ),
    "proposal_40_hat_brim": PipSpec(
        "Brim regrasp",
        CameraView((-0.392, 0.93, 1.047), (-0.012, 0.519, 0.888), 32),
        pullback=0.89,
    ),
    "proposal_43_roll_and_catch": PipSpec(
        "Ball path",
        CameraView((-0.086, 0.515, 1.423), (0.0, 0.47, 0.861), 25),
        pullback=1.17,
    ),
    "proposal_52_two_tools_apple": PipSpec(
        "Tool contact",
        CameraView((0.248, 0.926, 1.011), (0.0, 0.544, 0.904), 32),
        pullback=1.24,
    ),
    "proposal_58_wipe_plate_faces": PipSpec(
        "Pad contact",
        CameraView((-0.542, 0.803, 1.166), (-0.121, 0.358, 0.978), 26),
        pullback=0.47,
    ),
    "proposal_63_ball_plate_level": PipSpec(
        "Ball balance",
        CameraView((-0.301, 0.703, 1.659), (0.0, 0.519, 0.944), 23),
        pullback=0.65,
    ),
    "proposal_65_book_ramp_ball": PipSpec(
        "Ramp slope",
        CameraView((-0.224, 1.053, 0.968), (-0.079, 0.52, 0.906), 26),
        pullback=1.35,
    ),
    "proposal_71_meter_dice_cup": PipSpec(
        "Cup rim",
        CameraView((-0.241, 0.872, 1.114), (0.07, 0.49, 0.921), 31),
        pullback=1.2,
    ),
    "proposal_75_can_pyramid": PipSpec(
        "Stack contact",
        CameraView((-0.294, 0.843, 0.992), (0.01, 0.48, 0.91), 38),
        pullback=0.6,
    ),
    "putt_golf_ball": PipSpec(
        "Grip & ball",
        CameraView((0.28, 1.38, 0.92), (-0.06, 0.42, 0.56), 24),
        # The action title also contains "putt". Match the phase after the slash.
        stage_views={
            "/  Putt": CameraView((0.35, 1.00, 0.44), (-0.04, 0.42, 0.16), 28),
            "Follow through": CameraView((-0.34, 0.925, 0.625), (-0.32, 0.391, 0.18), 24),
            "Lift clear": CameraView((-0.34, 0.925, 0.625), (-0.32, 0.391, 0.18), 24),
            "Watch ball": CameraView((-0.30, 0.96, 0.62), (-0.77, 0.42, 0.12), 28),
        },
        active_stages=(
            "Surround grip",
            "Close hands",
            "Lift",
            "Address",
            "Backswing",
            "/  Putt",
            "Follow through",
            "Lift clear",
            "Watch ball",
        ),
    ),
    "unroll_bamboo_mat": PipSpec(
        "Mat roll",
        CameraView((-0.46, 0.94, 1.18), (0.0, 0.56, 0.86), 28),
        pullback=1.25,
    ),
    "tie_cow_hitch": PipSpec(
        "Knot wrap",
        CameraView((0.34, 0.88, 1.18), (0.0, 0.41, 1.07), 28),
        pullback=1.45,
    ),
    "drumkit": PipSpec(
        "Sticks & kit",
        CameraView((0.08, 1.24, 1.82), (0.0, 0.64, 0.86), 22),
    ),
    "concert_harp": PipSpec(
        "String plucks",
        CameraView((-0.78, 1.02, 1.24), (0.0, 0.54, 1.06), 28),
    ),
    "concert_cello": PipSpec(
        "Bow & strings",
        CameraView((-0.62, 1.16, 1.04), (-0.12, 0.44, 0.84), 28),
    ),
    "chopsticks_transfer": PipSpec(
        "Chopsticks and airborne catch",
        CameraView((-0.06422795, 0.87976546, 1.45658895), (-0.04, 0.48, 0.96), 29),
        active_stages=("tripod_close", "pinch", "air_catch",),
        stage_views={
            "tripod_close": CameraView((0.05, 0.96, 1.35), (0.28, 0.65, 1.02), 34),
            "pinch": CameraView((-0.01162509, 0.83169066, 1.18834698), (0.04, 0.54, 0.872), 31),
            "air_catch": CameraView((-0.20306744, 0.84541176, 1.37866126), (-0.12, 0.46, 0.99), 32),
        },
        pullback=1.42,
    ),
    "daily_tabletop_deal_playing_cards": PipSpec(
        "Single-card departures",
        CameraView((0.1773519, 0.84712928, 1.4225422), (-0.02, 0.45, 0.85), 35),
        active_stages=(
            "pinch_6",
            "distribute_6",
            "release_6",
            "pinch_5",
            "distribute_5",
            "release_5",
            "pinch_4",
            "distribute_4",
            "release_4",
        ),
        stage_views={
            "distribute_6": CameraView((0.00585603, 0.69792006, 1.18951888), (-0.02, 0.45, 0.849), 33),
            "distribute_5": CameraView((0.00585603, 0.69792006, 1.18951888), (-0.02, 0.45, 0.849), 33),
            "distribute_4": CameraView((0.00585603, 0.69792006, 1.18951888), (-0.02, 0.45, 0.849), 33),
        },
        pullback=1.42,
    ),
    "hanzi_pen_writing": PipSpec(
        "Nib and paper",
        CameraView((0.04, 0.645, 1.12), (0.04, 0.44, 0.825), 26),
        active_stages=("write_qiang", "write_nao", "write_ke", "write_ji", "finale_lift",),
        stage_views={
            "write_qiang": CameraView((-0.06471763, 0.61818327, 1.00597673), (-0.026, 0.44, 0.827), 35),
            "write_nao": CameraView((-0.02071763, 0.61818327, 1.00597673), (0.018, 0.44, 0.827), 35),
            "write_ke": CameraView((0.02328237, 0.61818327, 1.00597673), (0.062, 0.44, 0.827), 35),
            "write_ji": CameraView((0.06728237, 0.61818327, 1.00597673), (0.106, 0.44, 0.827), 35),
        },
        pullback=1.42,
    ),
    "proposal_88_edge_plate_retrieve": PipSpec(
        "Plate rim at table edge",
        CameraView((0.53, -0.17, 0.962), (0.168, 0.105, 0.852), 31),
        active_stages=(
            "push",
            "/  edge",
            "outside",
            "under_rim",
            "pinch",
            "support",
            "elevate",
            "lift",
            "return",
            "lower_inside",
        ),
        stage_views={
            "push": CameraView((0.45, 0.48, 1.35), (0.105, 0.25, 0.84), 25),
            "under_rim": CameraView((0.49, -0.07, 0.871), (0.196, 0.083, 0.842), 41),
            "pinch": CameraView((0.53, -0.17, 0.962), (0.168, 0.105, 0.852), 31),
        },
        pullback=1.42,
    ),
    "proposal_39_handoff_dumbbell": PipSpec(
        "Hand over a dumbbell",
        CameraView((0.28229839, 0.87468425, 1.05385665), (0.15999948, 0.45999202, 0.85700613), 26.0),
        active_stages=(
            "right_return_home+left_carry_place",
            "right_carry_center+left_stage",
            "left_approach_handoff",
            "left_descend_handoff",
            "left_descend_place",
            "left_grasp_handoff",
            "right_hold_center",
            "right_return_home",
            "right_grasp_hold",
            "left_return_home",
            "left_load_share",
            "right_approach",
            "left_only_hold",
            "right_descend",
            "bimanual_hold",
            "right_release",
            "right_retreat",
            "final_settle",
            "left_release",
            "left_retreat",
            "place_pause",
            "right_grasp",
            "right_lift",
            "left_stage",
            "settle",
        ),
        stage_views={
            "right_return_home+left_carry_place": CameraView((0.07103868, 1.09399069, 1.29007767), (-0.0900039, 0.54792607, 1.0308659), 26.0),
            "right_carry_center+left_stage": CameraView((0.20551108, 1.00581784, 1.2377709), (0.06471783, 0.52841482, 1.01115214), 26.0),
            "left_approach_handoff": CameraView((0.1078028, 0.94803704, 1.19951136), (-0.01449611, 0.53334481, 1.00266083), 26.0),
            "left_descend_handoff": CameraView((0.10779901, 0.94803754, 1.19951294), (-0.0144999, 0.53334531, 1.00266241), 26.0),
            "left_descend_place": CameraView((-0.0233929, 1.11481814, 1.24141251), (-0.19783031, 0.52333418, 0.9606406), 26.0),
            "left_grasp_handoff": CameraView((0.11214206, 0.95072959, 1.19932584), (-0.01015685, 0.53603736, 1.00247531), 26.0),
            "right_hold_center": CameraView((0.10726146, 0.94752855, 1.19929324), (-0.01503745, 0.53283632, 1.00244271), 26.0),
            "right_return_home": CameraView((-0.06785679, 0.95746095, 1.24778081), (-0.1901557, 0.54276872, 1.05093028), 26.0),
            "right_grasp_hold": CameraView((0.27631803, 0.88566659, 1.05577756), (0.15401912, 0.47097436, 0.85892703), 26.0),
            "left_return_home": CameraView((-0.08466685, 0.91596849, 1.05385126), (-0.20696576, 0.50127625, 0.85700073), 26.0),
            "left_load_share": CameraView((0.13182044, 0.96467395, 1.20832096), (0.00952154, 0.54998171, 1.01147043), 26.0),
            "right_approach": CameraView((0.28229726, 0.87467788, 1.05385135), (0.15999835, 0.45998564, 0.85700082), 26.0),
            "left_only_hold": CameraView((0.13170463, 0.96428967, 1.20867668), (0.00940573, 0.54959744, 1.01182615), 26.0),
            "right_descend": CameraView((0.2822972, 0.87467808, 1.05385144), (0.1599983, 0.45998585, 0.85700091), 26.0),
            "bimanual_hold": CameraView((0.11633016, 0.95205937, 1.19963883), (-0.00596875, 0.53736714, 1.0027883), 26.0),
            "right_release": CameraView((0.12455407, 0.9583642, 1.20497693), (0.00225516, 0.54367197, 1.0081264), 26.0),
            "right_retreat": CameraView((0.13171079, 0.96426088, 1.20881976), (0.00941188, 0.54956865, 1.01196923), 26.0),
            "final_settle": CameraView((-0.08466685, 0.91596849, 1.05385126), (-0.20696576, 0.50127625, 0.85700073), 26.0),
            "left_release": CameraView((-0.0841424, 0.91636025, 1.06022687), (-0.20644131, 0.50166802, 0.86337634), 26.0),
            "left_retreat": CameraView((-0.08466685, 0.91596849, 1.05385126), (-0.20696576, 0.50127625, 0.85700073), 26.0),
            "place_pause": CameraView((-0.08313122, 0.91849957, 1.0666231), (-0.20543013, 0.50380734, 0.86977258), 26.0),
            "right_grasp": CameraView((0.27923918, 0.87967882, 1.05471243), (0.15694027, 0.46498659, 0.8578619), 26.0),
            "right_lift": CameraView((0.31207868, 1.05635375, 1.19964069), (0.1484048, 0.50136687, 0.93619361), 26.0),
            "left_stage": CameraView((0.10595156, 0.94663564, 1.20016683), (-0.01634735, 0.53194341, 1.00331631), 26.0),
            "settle": CameraView((0.28229839, 0.87468425, 1.05385665), (0.15999948, 0.45999202, 0.85700613), 26.0),
        },
    ),
    "screwdriving": PipSpec(
        "Tighten a screw with a manual ratchet",
        CameraView((0.19848722, 0.96363456, 1.09877645), (0.07618832, 0.54894233, 0.90192592), 26.0),
        active_stages=(
            "wrist_prewind",
            "wrist_return",
            "align_guide",
            "verify_grip",
            "shaft_stop",
            "drive_hold",
            "withdraw",
            "approach",
            "settle",
            "orient",
            "engage",
            "close",
            "align",
            "drive",
            "lift",
        ),
        stage_views={
            "wrist_prewind": CameraView((0.06433882, 0.90888336, 1.14041617), (-0.05796008, 0.49419113, 0.94356564), 26.0),
            "wrist_return": CameraView((0.07457939, 0.90770625, 1.14371062), (-0.05006351, 0.48506597, 0.94308722), 26.0),
            "align_guide": CameraView((0.07974594, 0.97211563, 1.19761686), (-0.06034726, 0.49708636, 0.97212491), 26.0),
            "verify_grip": CameraView((0.18997877, 0.96226699, 1.09893575), (0.06767987, 0.54757476, 0.90208522), 26.0),
            "shaft_stop": CameraView((0.07438132, 0.89529645, 1.14962845), (-0.04791759, 0.48060422, 0.95277792), 26.0),
            "drive_hold": CameraView((0.07301526, 0.90472141, 1.14374514), (-0.05160758, 0.48214915, 0.94315404), 26.0),
            "withdraw": CameraView((0.07438132, 0.89529645, 1.14962851), (-0.04791758, 0.48060422, 0.95277798), 26.0),
            "approach": CameraView((0.19848722, 0.96363456, 1.09877645), (0.07618832, 0.54894233, 0.90192592), 26.0),
            "settle": CameraView((0.07438125, 0.89529643, 1.14962845), (-0.04791766, 0.4806042, 0.95277792), 26.0),
            "orient": CameraView((0.18782041, 1.2036279, 1.283704), (0.00086758, 0.56970656, 0.98278746), 26.0),
            "engage": CameraView((0.06485669, 0.90821163, 1.14049052), (-0.05744222, 0.4935194, 0.94364), 26.0),
            "close": CameraView((0.19302571, 0.96257389, 1.09916931), (0.07072681, 0.54788166, 0.90231878), 26.0),
            "align": CameraView((0.06512766, 0.90823845, 1.14734029), (-0.05717125, 0.49354622, 0.95048976), 26.0),
            "drive": CameraView((0.07163515, 0.90996233, 1.14414256), (-0.05321875, 0.4866066, 0.94317955), 26.0),
            "lift": CameraView((0.20412875, 0.98542037, 1.11755159), (0.07323158, 0.54157308, 0.90686143), 26.0),
        },
    ),
    "sop_module_repair": PipSpec(
        "Tool, cover and module bay",
        CameraView((0.11294336, 0.87060645, 1.42120503), (0.02, 0.515, 0.91), 26),
        active_stages=(
            "run_ccw",
            "grip_tab",
            "carry_cover",
            "remove_faulty_raise",
            "install_new_place",
            "fasten_cw",
            "test",
            "inspect_LED",
        ),
        stage_views={
            "run_ccw": CameraView((0.36, 0.78, 1.17), (0.082, 0.515, 0.91), 32),
            "install_new_place": CameraView((0.11294336, 0.87060645, 1.42120503), (0.02, 0.515, 0.91), 26),
            "test": CameraView((0.11, 0.14, 1.11), (0.052, 0.459, 0.88), 34),
        },
        pullback=1.42,
    ),
    "assemble_gears": PipSpec(
        "Shafts and gear teeth",
        CameraView((-0.00237696, 0.73555204, 1.13111102), (0.0, 0.51, 0.84), 31),
        active_stages=(
            "large_seat",
            "medium_seat",
            "small_seat",
            "drive_grasp",
            "drive_turn",
            "drive_release",
        ),
        stage_views={
            "large_seat": CameraView((-0.13, 0.7, 1.01), (-0.03, 0.52, 0.84), 37),
            "drive_turn": CameraView((0.0, 0.7, 1.165), (0.0, 0.52, 0.84), 39),
        },
        pullback=1.42,
    ),
    "proposal_15_remote_regrasp": PipSpec(
        "In-hand regrasp",
        CameraView((-0.22, 0.18, 1.19), (0.04, 0.46, 0.94), 27),
        active_stages=("grip", "lift", "regrasp", "point", "lower", "release",),
        stage_views={
            "regrasp": CameraView((-0.25, 0.27, 1.14), (0.04, 0.46, 0.96), 25),
            "point": CameraView((0.26, 0.19, 1.38), (0.1, 0.55, 0.94), 20),
        },
        pullback=1.42,
    ),
    "proposal_02_spoon_ball": PipSpec(
        "Spoon and golf ball",
        CameraView((0.65346488, 0.85653287, 1.27144827), (0.42, 0.55, 0.88), 24),
        active_stages=("scoop", "deliver",),
        stage_views={
            "scoop": CameraView((0.51390983, 0.73245314, 1.2006208), (0.425, 0.505, 0.87), 28),
            "deliver": CameraView((0.4882651, 0.9654825, 1.18697243), (0.305, 0.725, 0.88), 25),
        },
        pullback=1.42,
    ),
    "proposal_68_invert_bowl_plate": PipSpec(
        "Cover, turn and uncover",
        CameraView((0.35904087, 1.08610471, 1.15621618), (0.0, 0.56, 1.0), 24),
        active_stages=("/  cover", "invert", "remove_bowl",),
        stage_views={
            "/  cover": CameraView((0.28021236, 0.93130176, 1.1497542), (0.0, 0.62, 0.89), 24),
            "invert": CameraView((0.35904087, 1.08610471, 1.15621618), (0.0, 0.56, 1.0), 24),
            "remove_bowl": CameraView((0.2582335, 0.85055349, 1.29382345), (0.0, 0.52, 0.88), 24),
        },
        pullback=1.42,
    ),
    "proposal_100_balanced_tray_exchange": PipSpec(
        "Tray support and both cans",
        CameraView((0.06302434, 0.9010255, 1.68267256), (-0.09, 0.38, 0.93), 23),
        active_stages=(
            "insert_four_fingers",
            "raise_under",
            "transfer_weight",
            "transfer_rectangular",
            "transfer_round",
            "transfer_rectangular_back",
            "balance",
        ),
        stage_views={
            "insert_four_fingers": CameraView((-0.61, 0.86, 1.09), (-0.2, 0.6, 0.86), 28),
            "transfer_round": CameraView((0.06302434, 0.9010255, 1.68267256), (-0.09, 0.38, 0.93), 23),
        },
        pullback=1.42,
    ),
    "proposal_21_separate_nested_cups": PipSpec(
        "Outer and inner cups",
        CameraView((0.25, 1.12, 1.085), (0.065, 0.59, 0.904), 28),
        active_stages=("brace", "pinch", "extract", "translate", "seat", "release",),
    ),
    "proposal_03_pliers_nut": PipSpec(
        "Pliers and nut",
        CameraView((-0.25, 0.82, 1.13), (-0.03, 0.5, 0.85), 28),
        active_stages=("close_jaws", "lift_nut", "release_nut",),
        stage_views={
            "close_jaws": CameraView((-0.25, 0.82, 1.13), (-0.03, 0.5, 0.85), 28),
            "lift_nut": CameraView((-0.32, 0.76, 1.16), (-0.035, 0.5, 0.91), 26),
            "release_nut": CameraView((-0.34, 0.82, 1.37), (-0.19, 0.51, 0.91), 28),
        },
        pullback=1.42,
    ),
    "fold_phone": PipSpec(
        "Fold phone",
        CameraView((0.19, 0.085, 1.24), (0.0, 0.39, 0.94), 24),
        active_stages=("unfold", "lift_phone", "refold",),
        stage_views={
            "unfold": CameraView((0.19, 0.085, 1.24), (0.0, 0.39, 0.94), 24),
            "lift_phone": CameraView((0.13, 0.025, 1.11), (0.0, 0.408, 0.97), 26),
            "refold": CameraView((0.19, 0.085, 1.24), (0.0, 0.39, 0.94), 24),
        },
        pullback=1.42,
    ),
    "assemble_desktop_gpu": PipSpec(
        "Memory, GPU slot and switch",
        CameraView((-0.0124929, 1.01183491, 1.40191155), (0.065, 0.54, 0.88), 29),
        active_stages=(
            "Seating",
            "GPU pinch",
            "GPU carry",
            "GPU seat",
            "GPU release",
            "GPU inspect",
            "Pressing",
        ),
        stage_views={
            "Seating": CameraView((-0.21, 0.41, 1.16), (0.0, 0.535, 0.87), 29),
            "GPU seat": CameraView((-0.0124929, 1.01183491, 1.40191155), (0.065, 0.54, 0.88), 29),
            "Pressing": CameraView((0.59, 0.72, 1.075), (0.26, 0.57, 0.9), 33),
        },
        pullback=1.42,
    ),
    "open_laptop": PipSpec(
        "Leading edge and hinge",
        CameraView((0.49, 0.33, 0.96), (0.0, 0.45, 0.9), 30),
        active_stages=("probe", "pry", "open", "release",),
        stage_views={
            "probe": CameraView((0.297, 0.208, 0.865), (0.061, 0.34, 0.84), 41),
            "pry": CameraView((0.32, 0.3, 0.881), (0.061, 0.35, 0.858), 36),
            "open": CameraView((0.49, 0.33, 0.96), (0.0, 0.45, 0.9), 30),
        },
        pullback=1.42,
    ),
    "tray_carry": PipSpec(
        "Tray grips and load",
        CameraView((-0.05705206, 0.90298541, 1.39026863), (0.0, 0.47, 0.89), 21),
        active_stages=("insert", "thumb_clamp", "lift", "hold", "lower", "release",),
        stage_views={
            "thumb_clamp": CameraView((-0.5, 0.75, 1.03), (-0.16, 0.47, 0.85), 35),
            "hold": CameraView((-0.0197917, 1.23633027, 1.0588403), (0.0, 0.47, 0.95), 28),
        },
        pullback=1.42,
    ),
    "solve_hanoi": PipSpec(
        "Hanoi rings",
        CameraView((0.18760465, 1.31284681, 1.22048505), (0.0, 0.5, 0.963), 27),
        active_stages=("_grip", "_lift", "_carry", "_align", "_seat", "_open",),
    ),
    "sop_qc_packaging": PipSpec(
        "Scan, stamp and dispatch a parcel",
        CameraView((0.01993337, 1.15098203, 1.22126202), (-0.17499999, 0.49000023, 0.90750014), 26.0),
        active_stages=(
            "center_before_lower",
            "stamp_back_clear",
            "card_open_clear",
            "trigger_release",
            "clear_dispatch",
            "card_stow_left",
            "stamp_withdraw",
            "approach_tool",
            "stamp_release",
            "check_product",
            "card_approach",
            "stamp_descend",
            "card_withdraw",
            "stamp_bypass",
            "box_dispatch",
            "pull_trigger",
            "lid_approach",
            "card_descend",
            "card_preload",
            "stamp_return",
            "card_release",
            "stamp_press",
            "stamp_raise",
            "remove_tool",
            "return_tool",
            "aim_scanner",
            "scan_window",
            "stamp_ready",
            "box_descend",
            "box_release",
            "clear_tool",
            "steady_aim",
            "stamp_dock",
            "home_right",
            "ready_tool",
            "clear_dock",
            "align_dock",
            "check_tool",
            "lid_behind",
            "stamp_grip",
            "stamp_lift",
            "enter_tool",
            "stamp_seat",
            "open_clear",
            "card_carry",
            "stamp_hold",
            "close_lid",
            "box_ready",
            "card_lift",
            "open_tool",
            "clear_lid",
            "dock_tool",
            "box_touch",
            "card_seat",
            "card_hold",
            "stamp_aim",
            "box_seat",
            "withdraw",
            "box_lift",
            "encircle",
            "lid_hold",
            "box_grip",
            "approach",
            "preload",
            "release",
            "descend",
            "settle",
            "carry",
            "seat",
            "rest",
            "hold",
            "lift",
            "home",
        ),
        stage_views={
            "center_before_lower": CameraView((0.07424297, 0.97529538, 1.13181508), (-0.06511899, 0.5027456, 0.90750011), 26.0),
            "stamp_back_clear": CameraView((0.42610824, 1.34037017, 1.38484585), (0.16300597, 0.44824064, 0.9613603), 26.0),
            "card_open_clear": CameraView((0.07916818, 0.88502159, 1.08035128), (-0.04313073, 0.47032936, 0.88350075), 26.0),
            "trigger_release": CameraView((0.21313634, 1.24838269, 1.36031324), (-0.01385909, 0.47868453, 0.99494471), 26.0),
            "clear_dispatch": CameraView((0.32341465, 0.90905004, 1.13579454), (0.18406565, 0.43654422, 0.91150045), 26.0),
            "card_stow_left": CameraView((0.07887211, 0.88763487, 1.08694352), (-0.04342679, 0.47294264, 0.89009299), 26.0),
            "stamp_withdraw": CameraView((0.4008226, 1.32253583, 1.27167599), (0.16288824, 0.51574586, 0.88870033), 26.0),
            "approach_tool": CameraView((0.32141248, 1.38343576, 1.34427829), (0.0693114, 0.52860913, 0.93850007), 26.0),
            "stamp_release": CameraView((0.40086606, 1.32266192, 1.27187625), (0.1628946, 0.51574616, 0.88884088), 26.0),
            "check_product": CameraView((0.01719229, 1.13368765, 1.21684998), (-0.17499999, 0.48200037, 0.90750011), 26.0),
            "card_approach": CameraView((-0.00465856, 1.02759562, 1.15167921), (-0.17499999, 0.45000036, 0.87750014), 26.0),
            "stamp_descend": CameraView((0.40114623, 1.32360917, 1.27177871), (0.16314798, 0.51660256, 0.88870021), 26.0),
            "card_withdraw": CameraView((0.07916818, 0.88502159, 1.08035137), (-0.04313072, 0.47032936, 0.88350084), 26.0),
            "stamp_bypass": CameraView((0.42744559, 1.38701716, 1.38532048), (0.16401791, 0.49378422, 0.96131115), 26.0),
            "box_dispatch": CameraView((0.30263603, 1.29705867, 1.33250766), (0.05848096, 0.46917543, 0.93951922), 26.0),
            "pull_trigger": CameraView((0.21364895, 1.25156959, 1.36150853), (-0.01380299, 0.48032351, 0.99540522), 26.0),
            "lid_approach": CameraView((0.07406113, 0.97529331, 1.13181395), (-0.06530013, 0.5027459, 0.90750011), 26.0),
            "card_descend": CameraView((-0.00465856, 1.02759562, 1.15167921), (-0.17499999, 0.45000036, 0.87750014), 26.0),
            "card_preload": CameraView((-0.00462758, 1.02764478, 1.15178582), (-0.17500072, 0.44994202, 0.87755572), 26.0),
            "stamp_return": CameraView((0.42581653, 1.38337215, 1.38434339), (0.16300186, 0.49221781, 0.96132075), 26.0),
            "card_release": CameraView((0.07926623, 0.88486106, 1.08075349), (-0.04303268, 0.47016883, 0.88390296), 26.0),
            "stamp_press": CameraView((0.10112676, 0.88134902, 1.1023197), (-0.02117215, 0.46665679, 0.90546917), 26.0),
            "stamp_raise": CameraView((0.14372629, 1.02653858, 1.21973943), (-0.02165591, 0.46575914, 0.95354267), 26.0),
            "remove_tool": CameraView((0.36845924, 1.51932269, 1.47197054), (0.07677826, 0.53028822, 1.00248512), 26.0),
            "return_tool": CameraView((0.39418438, 1.64008721, 1.55417332), (0.07444969, 0.55592793, 1.03953304), 26.0),
            "aim_scanner": CameraView((0.3902737, 1.63556208, 1.55389784), (0.0715716, 0.55490416, 1.04091962), 26.0),
            "scan_window": CameraView((0.21337855, 1.24993078, 1.36091524), (-0.01384285, 0.47946642, 0.99518301), 26.0),
            "stamp_ready": CameraView((0.40114623, 1.32360917, 1.27177871), (0.16314798, 0.51660256, 0.88870021), 26.0),
            "box_descend": CameraView((0.07406181, 0.97529406, 1.13181403), (-0.06529947, 0.50274655, 0.90750014), 26.0),
            "box_release": CameraView((0.32428022, 0.91011791, 1.13571545), (0.18497948, 0.4377757, 0.91149902), 26.0),
            "clear_tool": CameraView((0.32576221, 1.39156894, 1.34757742), (0.07161167, 0.52979299, 0.93850043), 26.0),
            "steady_aim": CameraView((0.2128146, 1.25070457, 1.36108594), (-0.01437438, 0.48035011, 0.99540588), 26.0),
            "stamp_dock": CameraView((0.42596416, 1.40751718, 1.37841509), (0.16300831, 0.51588412, 0.9551652), 26.0),
            "home_right": CameraView((0.07424297, 0.97529538, 1.13181508), (-0.06511899, 0.5027456, 0.90750011), 26.0),
            "ready_tool": CameraView((0.32141248, 1.38343576, 1.34427829), (0.0693114, 0.52860913, 0.93850007), 26.0),
            "clear_dock": CameraView((0.32575171, 1.39149147, 1.34756053), (0.07161164, 0.52975103, 0.9385004), 26.0),
            "align_dock": CameraView((0.36429873, 1.51263404, 1.46869524), (0.07444996, 0.52981222, 1.0021589), 26.0),
            "check_tool": CameraView((0.32575146, 1.39149005, 1.34756001), (0.07161163, 0.52975041, 0.93850025), 26.0),
            "lid_behind": CameraView((0.07406113, 0.97529331, 1.13181395), (-0.06530013, 0.5027459, 0.90750011), 26.0),
            "stamp_grip": CameraView((0.4016291, 1.32398591, 1.27246213), (0.16352293, 0.51661335, 0.88920992), 26.0),
            "stamp_lift": CameraView((0.42619765, 1.40760422, 1.37684572), (0.1635233, 0.51692565, 0.95404892), 26.0),
            "enter_tool": CameraView((0.32141248, 1.38343576, 1.34427829), (0.0693114, 0.52860913, 0.93850007), 26.0),
            "stamp_seat": CameraView((0.1487915, 1.04230178, 1.23142209), (-0.02089981, 0.46691094, 0.95828944), 26.0),
            "open_clear": CameraView((0.01719229, 1.13368765, 1.21684998), (-0.17499999, 0.48200037, 0.90750011), 26.0),
            "card_carry": CameraView((0.03687717, 1.09345201, 1.24270494), (-0.15300619, 0.44959381, 0.93707147), 26.0),
            "stamp_hold": CameraView((0.10016369, 0.8811943, 1.10065497), (-0.02213521, 0.46650207, 0.90380444), 26.0),
            "close_lid": CameraView((0.07406127, 0.97529402, 1.13181423), (-0.06530014, 0.50274608, 0.90750014), 26.0),
            "box_ready": CameraView((0.07406134, 0.97529424, 1.13181414), (-0.06530005, 0.50274637, 0.90750008), 26.0),
            "card_lift": CameraView((0.02693524, 1.13566004, 1.26146295), (-0.17541498, 0.44952908, 0.93576299), 26.0),
            "open_tool": CameraView((0.32612371, 1.39377172, 1.34841076), (0.07161333, 0.53077564, 0.93875458), 26.0),
            "clear_lid": CameraView((0.0740612, 0.97529392, 1.13181409), (-0.06530014, 0.50274621, 0.90750011), 26.0),
            "dock_tool": CameraView((0.35926686, 1.50702618, 1.46503033), (0.07141969, 0.53099141, 1.00171574), 26.0),
            "box_touch": CameraView((0.07406198, 0.97529476, 1.1318145), (-0.06529948, 0.50274664, 0.90750032), 26.0),
            "card_seat": CameraView((0.11858416, 1.01610291, 1.19544891), (-0.04298275, 0.46826038, 0.93539318), 26.0),
            "card_hold": CameraView((-0.00465865, 1.02759746, 1.15168015), (-0.17500063, 0.45000036, 0.8775002), 26.0),
            "stamp_aim": CameraView((0.42663078, 1.34105287, 1.38490991), (0.16348412, 0.44877282, 0.96135291), 26.0),
            "box_seat": CameraView((0.32318098, 0.91148241, 1.13681763), (0.18319453, 0.4368151, 0.9114975), 26.0),
            "withdraw": CameraView((0.01719231, 1.13368769, 1.21684999), (-0.17499997, 0.48200037, 0.90750011), 26.0),
            "box_lift": CameraView((0.10013809, 1.06290705, 1.20259786), (-0.06494945, 0.50312673, 0.93687537), 26.0),
            "encircle": CameraView((0.07424297, 0.97529538, 1.13181508), (-0.06511899, 0.5027456, 0.90750011), 26.0),
            "lid_hold": CameraView((0.0740611, 0.97529352, 1.13181394), (-0.06530013, 0.50274619, 0.90750014), 26.0),
            "box_grip": CameraView((0.07406199, 0.97529493, 1.13181458), (-0.06529945, 0.50274688, 0.90750044), 26.0),
            "approach": CameraView((0.01993333, 1.15098191, 1.22126191), (-0.175, 0.49000023, 0.90750008), 26.0),
            "preload": CameraView((0.01983863, 1.15085379, 1.22120094), (-0.17505686, 0.49000041, 0.90750002), 26.0),
            "release": CameraView((0.01719234, 1.13368772, 1.21685001), (-0.17499996, 0.48200037, 0.90750011), 26.0),
            "descend": CameraView((0.01993333, 1.15098191, 1.22126191), (-0.175, 0.49000023, 0.90750008), 26.0),
            "settle": CameraView((0.01993337, 1.15098203, 1.22126202), (-0.17499999, 0.49000023, 0.90750014), 26.0),
            "carry": CameraView((0.03552803, 1.20278226, 1.2744592), (-0.17499998, 0.48892199, 0.9355964), 26.0),
            "seat": CameraView((0.03336348, 1.18852097, 1.27088001), (-0.17499998, 0.48200028, 0.93550124), 26.0),
            "rest": CameraView((0.32244871, 0.90834521, 1.13579278), (0.1831006, 0.43584235, 0.91150009), 26.0),
            "hold": CameraView((0.01993332, 1.15098214, 1.22126196), (-0.17500004, 0.49000035, 0.90750008), 26.0),
            "lift": CameraView((0.03489782, 1.20268203, 1.27313881), (-0.17529893, 0.48994501, 0.9348092), 26.0),
            "home": CameraView((0.32244872, 0.9083454, 1.13579294), (0.18310054, 0.43584234, 0.91150015), 26.0),
        },
    ),
    "kettle_pour": PipSpec(
        "Top bar and spout",
        CameraView((-0.13, 0.82, 1.32), (0.375, 0.52, 1.014), 26),
        active_stages=(
            "handle",
            "lift_and_align",
            "tilt_and_pour",
            "return_upright",
            "replace",
            "release",
        ),
        stage_views={
            "handle": CameraView((0.04, 0.87, 1.22), (0.404, 0.602, 1.031), 34),
            "tilt_and_pour": CameraView((-0.14, 0.22, 1.13), (0.342, 0.435, 0.974), 30),
        },
        pullback=1.42,
    ),
    "lift_basket": PipSpec(
        "Raise the handles and move a basket",
        CameraView((0.19411272, 1.2706388, 1.32398388), (-0.02524735, 0.373583, 0.94035378), 26.0),
        active_stages=(
            "insert",
            "engage",
            "lever",
            "open",
            "lift",
            "carry",
            "lower",
            "release",
        ),
        stage_views={
            "engage": CameraView((0.19214578, 1.27125556, 1.32392851), (-0.02721428, 0.37419976, 0.94029841), 26.0),
            "lever": CameraView((0.34203928, 1.19319202, 1.43874702), (0.12267922, 0.29613622, 1.05511693), 24.0),
            "carry": CameraView((0.19411261, 1.27049682, 1.32408131), (-0.02524745, 0.37344102, 0.94045121), 31.0),
            "lower": CameraView((0.34184717, 1.18984501, 1.32397125), (0.1224871, 0.29278921, 0.94034115), 28.0),
        },
    ),
    "proposal_33_battery_gap": PipSpec(
        "Battery gap and pinch",
        CameraView((0.27, 0.11, 1.19), (0.0, 0.52, 0.86), 27),
        active_stages=(
            "touch",
            "draw",
            "clear",
            "exposed",
            "shape",
            "lower",
            "pinch",
            "lift",
            "seat",
            "open",
        ),
        stage_views={
            "draw": CameraView((-0.04, 0.19, 1.04), (0.004, 0.57, 0.86), 34),
            "pinch": CameraView((0.21, 0.27, 1.05), (0.004, 0.52, 0.85), 36),
            "seat": CameraView((-0.24, 0.11, 1.04), (0.004, 0.44, 0.84), 36),
        },
        pullback=1.42,
    ),
    "operate_scissors": PipSpec(
        "Scissor handles",
        CameraView((0.13, 0.35, 1.33), (-0.015, 0.58, 0.83), 26),
        active_stages=("insert", "open", "hold_open", "close", "release",),
        stage_views={
            "open": CameraView((0.02, 0.43, 1.26), (-0.012, 0.55, 0.83), 26),
            "close": CameraView((-0.18, 0.35, 1.15), (-0.012, 0.55, 0.83), 27),
        },
        pullback=1.42,
    ),
    "rotate_tube_cap": PipSpec(
        "Tube and cap",
        CameraView((0.21, 1.005, 1.151), (0.0, 0.6, 0.97), 34),
        active_stages=("steady", "grasp", "turn", "move_brace", "repinch", "relax",),
    ),
}


def get_pip_spec(scene):
    return PIP_SPECS.get(scene, PipSpec("Close-up"))
