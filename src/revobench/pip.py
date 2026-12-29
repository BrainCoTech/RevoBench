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
}


def get_pip_spec(scene):
    return PIP_SPECS.get(scene, PipSpec("Close-up"))
