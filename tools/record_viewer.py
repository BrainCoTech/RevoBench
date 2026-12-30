"""Record the native Viewer at 30 fps with a fixed global view and adaptive PiP.

Run in the Isaac Sim Python environment with imageio-ffmpeg installed, e.g.
    python tools/record_viewer.py --pip adaptive coffee_handle_turn lift_carton
"""

import argparse
import hashlib
import json
import tempfile
import traceback
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageFont

FPS = 30
WINDOW = (1680, 1050)
DETAIL = "/World/Detail"
CUBE_EXAMPLE = (2, 2)
PERCENTAGES = (5, 35, 70, 95)
SPIN_TICKS = 6 * 60


@dataclass(frozen=True)
class Recipe:
    actions: tuple[str, ...]
    # Strings are StringField values, integers are zero-based ComboBox indices.
    inputs: tuple[str | int, ...] = ()
    detail: bool = True
    detail_focal_length: float | None = None
    timeout_s: int = 120
    # Optional eye and target in world coordinates for a fixed recording view.
    detail_view: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None


RECIPES = {
    # Leave room for the raised palm when carrying the plug and turning the nut.
    "assembly_bench": Recipe(("Thread Nut", "Mesh Gear", "Insert Plug"), detail_focal_length=16),
    "beanbag_toss": Recipe(("Pick Up R", "Continuous Toss")),
    # Toss to R includes the receiving hand's dorsal roll in the same PhysX stage.
    "coin_roll": Recipe(("Roll Right", "Toss to L", "Toss to R"), (1,)),
    "solve_burr_puzzle": Recipe(("Brace", "Pull Key", "Park Key", "Lift Post")),
    "cube_reorient": Recipe(("Scramble", "Solve"), (0,), detail_focal_length=17),
    "double_dice_reorient": Recipe(("Turn",), (1, 4), detail=False),
    # At peak lift the thumb rises above the tong plunger.
    "bun_weighing": Recipe(("Execute", "Add One", "Remove One"), ("36",), detail_focal_length=15),
    "desk_organization": Recipe(("Run All",)),
    # The Detail crop cuts through the near lettuce plate and the resting hands.
    "make_burger": Recipe(("Run All",), detail=False),
    "fruit_basket": Recipe(("Fill Basket",)),
    # The lifting hand rises above even a wide Detail view during the carry.
    "lift_bucket": Recipe(("Carry Bucket",), detail=False),
    "open_fridge": Recipe(("Open Fridge",)),
    "plug_charger": Recipe(("Plug In",)),
    "rotate_knob": Recipe(("Turn Knob",)),
    "bakery_tongs": Recipe(("Pick Up Tongs", "First Loaf", "Second Loaf", "Return Tongs")),
    "folder_store_pen": Recipe(("Lift Pen", "Open", "Store Pen", "Close"), detail_focal_length=12),
    # See both bottles past the returning forearm and the door past the robot's head.
    "fridge_drinks": Recipe(
        ("Open Door", "Take Orange", "Take Lime", "Close Door"),
        detail_focal_length=18,
        detail_view=((-0.27, -0.25, 2.25), (-0.03, 0.42, 1.04)),
    ),
    "kitchen": Recipe(("Serve from Wok",)),
    "lift_pot_lid": Recipe(("Lift Lid", "Lower Lid")),
    "open_book": Recipe(("Take Book", "Set Down", "Open"), detail_focal_length=21),
    "sop_lab_pipetting": Recipe(("Pick Up", "Press", "Dock")),
    "insert_pipette": Recipe(("Insert Pipette",), detail_focal_length=16),
    "install_dimm_power_on": Recipe(("Install DIMM", "Power On")),
    "swap_dslr_lens": Recipe(("Remove 50mm", "Mount 85mm")),
    "type_text": Recipe(("Type",), ("RevoBench",)),
}

# Keep the CLI importable before SimulationApp starts. Importing the tabletop
# controllers here would import USD before Kit has installed its bindings.
TABLETOP = {
    "slide_utility_knife": "Extend and Retract",
    "daily_tabletop_scrub_cup_interior": "Scrub cup interior",
    "daily_tabletop_sweep_waste_into_dustpan": "Sweep into Pan",
    "daily_tabletop_unscrew_bottle_cap": "Unscrew bottle cap",
    "proposal_05_erase_board": "Erase board",
    "proposal_07_turn_bread": "Turn bread",
    "proposal_16_extract_brushpen": "Extract brushpen",
    "proposal_24_pack_tetris": "Pack pieces",
    "proposal_27_reindex_tubes": "Swap tubes",
    "proposal_28_extract_l_piece": "Turn through gap",
    "proposal_31_bottom_book": "Unload and pull",
    "proposal_38_two_bottles_one_grasp": "Move both bottles",
    "proposal_40_hat_brim": "Regrip and turn",
    "proposal_43_roll_and_catch": "Roll and catch",
    "proposal_50_stamp_notebook": "Stamp notebook",
    "proposal_52_two_tools_apple": "Transfer apple",
    "proposal_55_roller_sponge": "Roll over sponge",
    "proposal_58_wipe_plate_faces": "Wipe both faces",
    "proposal_63_ball_plate_level": "Carry the plate",
    "proposal_65_book_ramp_ball": "Build ramp and roll",
    "proposal_71_meter_dice_cup": "Pour one at a time",
    "proposal_72_cup_to_cup_ball": "Pour golf ball",
    "proposal_75_can_pyramid": "Stack cans",
    "proposal_76_utensil_safe_handover": "Hand over knife safely",
    "proposal_91_loaded_skillet_support": "Move loaded skillet",
    "putt_golf_ball": "Bimanual golf putt",
    "unroll_bamboo_mat": "Unroll bamboo mat",
    "tie_cow_hitch": "Tie cow hitch",
    "drumkit": "Rock Groove",
    "concert_harp": "Play Canon in D",
    "concert_cello": "Bach · BWV 1007",
    "chopsticks_transfer": "Chopsticks and raised saucer",
    "daily_tabletop_deal_playing_cards": "Deal 3 playing cards",
    "hanzi_pen_writing": "Writing pen",
    "proposal_88_edge_plate_retrieve": "Edge plate rim",
    "proposal_39_handoff_dumbbell": "Hand over a dumbbell",
    "screwdriving": "Tighten a screw with a manual ratchet",
    "sop_module_repair": "SOP module repair",
    "assemble_gears": "Three gears",
    "proposal_15_remote_regrasp": "Remote in hand",
    "proposal_02_spoon_ball": "Spoon, bowl and ball",
    "proposal_68_invert_bowl_plate": "Bowl and cover plate",
    "proposal_100_balanced_tray_exchange": "Tray exchange",
    "proposal_21_separate_nested_cups": "Separate nested cups",
    "proposal_03_pliers_nut": "Pliers and nut",
    "fold_phone": "Fold phone",
    "assemble_desktop_gpu": "Desktop GPU",
    "open_laptop": "Laptop lid and base",
    "tray_carry": "Tray and food",
    "solve_hanoi": "Solve Hanoi",
    "sop_qc_packaging": "Scan, stamp and dispatch a parcel",
    "kettle_pour": "Kettle crossbar",
    "lift_basket": "Raise the handles and move a basket",
    "proposal_33_battery_gap": "Battery in the gap",
    "operate_scissors": "Scissor handles",
    "rotate_tube_cap": "Rotate and return cap",
}

ALL_RECIPES = {
    **RECIPES,
    **{scene: Recipe((title,)) for scene, title in TABLETOP.items()},
    **{
        f"desk_{desk}": Recipe(("Run All",))
        for desk in ("books", "cup", "drawer", "glasses", "pens")
    },
    "carry_dutch_oven": Recipe(("Carry Pot",)),
    "coffee_handle_turn": Recipe(("Unlock & Relock",)),
    "dj_turntable": Recipe(("DJ Set",)),
    "fasten_screw": Recipe(("Pick Up", "Fasten", "Dock")),
    "hammer": Recipe(("Pick Up Hammer", "Drive Nail")),
    "insert_peg": Recipe(("Insert Peg",)),
    "insert_pen": Recipe(("Insert Pen",)),
    "lift_carton": Recipe(("Move Carton",)),
    "lift_kettle_lid": Recipe(("Lift Lid", "Lower Lid")),
    "open_stapler": Recipe(("Open", "Load Strip", "Close")),
    "pen_spin": Recipe(("Grasp & Start", "Stop")),
    "power_drill": Recipe(("Pick Up Drill", "Align", "Put Back")),
    "pull_jenga_block": Recipe(("Probe", "Extract", "Stack")),
    "stack_blocks": Recipe(("Stack Cylinder", "Stack Cube")),
    "wooden_labyrinth": Recipe(("Lift Board", "Guide Marble", "Set Down")),
}


def parse_args(argv=None, *, tabletop=False):
    available = TABLETOP if tabletop else ALL_RECIPES
    defaults = TABLETOP if tabletop else RECIPES
    output = Path("build/tabletop/viewer" if tabletop else "build/viewer")
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog=f"Without scene names, record these {len(defaults)} scenes: {', '.join(defaults)}.",
    )
    parser.add_argument("scenes", nargs="*", help="Scene names in recording order")
    parser.add_argument(
        "--all",
        action="store_true",
        help=f"Record all {len(available)} {'tabletop ' if tabletop else ''}scenes",
    )
    parser.add_argument(
        "--pip",
        choices=("off", "adaptive", "always"),
        default="adaptive",
        help="Show the viewport inset during active stages (default), always, or never",
    )
    parser.add_argument(
        "--output", type=Path, default=output, help="Output folder (default: %(default)s)"
    )
    parser.add_argument("--gpu", type=int, default=0, help="Kit/Vulkan physical GPU index")
    args = parser.parse_args(argv)
    if args.all and args.scenes:
        parser.error("Use either --all or explicit scene names")
    args.scenes = args.scenes or list(available if args.all else defaults)
    unknown = set(args.scenes) - available.keys()
    if unknown:
        parser.error(f"Unknown scene(s): {', '.join(sorted(unknown))}")
    if len(set(args.scenes)) != len(args.scenes) or args.gpu < 0:
        parser.error("Use unique scenes and a nonnegative GPU index")
    return args


def choose_camera(stage, viewport, recipe):
    # Viewer.load has already set the scene's calibrated Perspective pose.
    camera = stage.GetPrimAtPath(DETAIL)
    # After switching scenes, Kit can leave a valid but empty Camera definition
    # in World0.usd. A real Detail camera also has a calibrated transform.
    if camera.IsValid() and recipe.detail and camera.GetAttribute("xformOpOrder").Get():
        if recipe.detail_focal_length is not None or recipe.detail_view is not None:
            from pxr import Sdf, Usd

            from revobench.pip import CameraView, camera_transform

            # Viewer.load replaces the sublayers on scene changes. Keep the
            # camera overrides separate from the motion layer that Skills clears.
            lens = Sdf.Layer.CreateAnonymous("recording_lens")
            stage.GetSessionLayer().subLayerPaths.insert(0, lens.identifier)
            with Usd.EditContext(stage, lens):
                focal = recipe.detail_focal_length
                if focal is not None and not camera.GetAttribute("focalLength").Set(focal):
                    raise RuntimeError("Could not set Detail focal length")
                if recipe.detail_view is not None:
                    pose = camera_transform(CameraView(*recipe.detail_view))
                    if not camera.GetAttribute("xformOp:transform").Set(pose):
                        raise RuntimeError("Could not set Detail transform")
        viewport.camera_path = DETAIL
    return str(viewport.camera_path)


def camera_state(stage, path):
    """Guard against moving a camera in place as well as switching camera paths."""
    from pxr import Usd, UsdGeom

    camera = UsdGeom.Camera.Get(stage, path)
    pose = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return {
        "camera_to_world": [list(row) for row in pose],
        "focal_length": camera.GetFocalLengthAttr().Get(),
    }


def configure(skills, recipe):
    if len(skills.inputs) != len(recipe.inputs):
        raise RuntimeError(f"{skills.scene}: unexpected Viewer inputs")
    for field, value in zip(skills.inputs, recipe.inputs):
        if isinstance(value, str):
            field.model.set_value(value)
        else:
            field.model.get_item_value_model().as_int = value


def check_status(skills):
    status = skills.status.text
    if skills.status.tooltip or any(
        word in status.lower() for word in ("retry", "error", "failed", "needs teacher.pt")
    ):
        raise RuntimeError(f"{skills.scene}: {skills.status.tooltip or status}")


def start_step(skills, index, title):
    if skills.running and not (skills.scene == "pen_spin" and title == "Stop"):
        raise RuntimeError(f"{skills.scene}: still running before {title}")
    if title == "Run All":
        if skills.run_all is None or not skills.run_all.enabled or skills.index != 0:
            raise RuntimeError(f"{skills.scene}: Run All unavailable")
        skills.run_remaining()
    else:
        key = index
        if skills.scene == "beanbag_toss":
            key = ("pickup_right", "continuous")[index]
        elif skills.scene == "coin_roll":
            key = ("right", "toss_right_to_left", "toss_left_to_right")[index]
        elif skills.scene == "pen_spin":
            key = ("start", "stop")[index]
        elif skills.scene == "lift_carton":
            # Button 0 only randomizes the goal. Use the authored placement.
            key = 1
        button = skills.buttons.get(key)
        if button is None or not button.enabled or button.text != title:
            raise RuntimeError(f"{skills.scene}: {title} unavailable at {key}")
        if skills.scene == "beanbag_toss":
            skills.beanbag(key)
        elif skills.scene == "coin_roll":
            if index == 0:
                skills.roll(key)
            else:
                skills.toss(key, "right" if index == 1 else "left")
        elif skills.scene == "pen_spin":
            skills.spin(key)
        else:
            skills.start(key)
    check_status(skills)
    session = skills.session
    if not skills.running or session is None:
        raise RuntimeError(f"{skills.scene}: {title} did not start ({skills.status.text})")
    if skills.scene == "cube_reorient" and index == 0:
        # run() is a generator. Limit its example choice before its first tick.
        if session.task.depth != 0 or CUBE_EXAMPLE not in session.task.examples:
            raise RuntimeError("Expected the verified Examples preset")
        session.task.examples = (CUBE_EXAMPLE,)
    return session


def verify_step(skills, session, index, title, metrics):
    """Skills.update closes most sessions on the last tick. Keep the original results."""
    check_status(skills)
    scene = skills.scene
    status = skills.status.text

    def require(ok):
        if not ok:
            raise RuntimeError(f"{scene}: unverified {title} ({status})")

    if scene == "pen_spin":
        require(skills.session is session and skills.sequence is None)
        if index == 0:
            require(skills.running and session.tick >= SPIN_TICKS and session.last_motion_tick > 0)
            metrics["spin_ticks"] = session.tick
        else:
            require(not skills.running and not skills.drive and status.endswith("Stopped"))
            require(session.tick >= skills.brake_until)
            metrics["physics_steps"] = session.tick * 8
        return
    require(not skills.running and skills.sequence is None)
    if scene == "beanbag_toss":
        require(session.complete and session.side == "right")
        if index == 0:
            require(status.startswith("Right hand") and session.skill == "pickup")
        else:
            # Beanbag.step rejects contact with the table on every toss substep.
            require(skills.beanbag_catches == 6 and status.startswith("6 catches"))
            metrics.update(catches=6, holding=session.side)
        return
    if scene == "coin_roll":
        require(session.complete and session.reached == 4 and session.flips == 3)
        require(session.hold >= 120 and session.returning == (index == 2))
        if index == 0:
            require(not session.toss and status.startswith("Roll complete"))
            metrics["right_roll_flips"] = session.flips
        else:
            hand = "Left" if index == 1 else "Right"
            require(session.toss and session.caught and session.flight >= 96)
            require(session.can_return == (index == 1) and f"{hand} hand caught" in status)
            metrics[f"to_{hand.lower()}_flight_s"] = session.flight / 480
            if index == 2:
                metrics["left_roll_flips"] = session.flips
        return

    task = session.task
    if scene == "assembly_bench":
        target = task.targets[index]
        require(task.completed == set(range(index + 1)))
        require(all(task.results.get(t, {}).get("passed") for t in task.targets[: index + 1]))
        require(metrics.get("panel_contact_frames", {}).get(target, 0) > 0)
        require(status.startswith("Assembly complete" if index == 2 else title + " complete"))
        metrics["stations"] = task.results
    elif scene == "lift_carton":
        require(skills.index == 0 and status.startswith("Carton placed"))
        require(skills.buttons[0].enabled)
    elif scene == "bun_weighing":
        expected = (36, 50, 36)[index]
        require(
            "Stable" in status and task.grams == expected and abs(task.result - expected) <= 0.25
        )
        require(task.count == (3, 4, 3)[index])
        metrics.setdefault("grams", []).append(float(task.result))
    elif scene == "double_dice_reorient":
        faces = task.up()
        require(status.startswith("Top faces") and faces == task.faces == (2, 5))
        metrics["faces"] = faces
    elif scene == "type_text":
        require(status == "Type complete" and task.output == RECIPES[scene].inputs[0])
        metrics["text"] = task.output
    elif scene == "cube_reorient":
        require(skills.index == index + 1 and task.seed == CUBE_EXAMPLE[0])
        if index == 0:
            require(status.startswith("Scrambled") and skills.buttons[1].enabled)
            metrics["example"] = CUBE_EXAMPLE
        else:
            # The controller checks measured facelets again after the final hold.
            require(status.startswith("Solved") and task.tracker.solved)
            metrics["solved"] = True
    else:
        end = len(task.actions) if title == "Run All" else index + 1
        require(skills.index == end and status.startswith(task.actions[end - 1] + " complete"))
        if title == "Run All":
            require(not skills.chaining and metrics.get("actions") == list(task.actions))
        if scene == "desk_organization":
            require(task.off)
        if scene in TABLETOP or scene == "coffee_handle_turn":
            require(bool(task.result))
            metrics["result"] = task.result
            if scene in TABLETOP:
                require(len(task.frames) > 0)
                metrics["skill_ticks"] = len(task.frames)
    metrics["physics_steps"] = session.clock


def play(skills, recipe, metrics, steps):
    """Yield the next clock increment once per captured frame, including idle holds."""
    for _ in range(10):
        yield 1 / FPS
    for index, title in enumerate(recipe.actions):
        session = start_step(skills, index, title)
        print("START", skills.scene, title, flush=True)
        # The first of each pair of 60 Hz ticks is due immediately at start().
        yield 1 / 60 + 1e-6
        for frame in range(recipe.timeout_s * FPS):
            check_status(skills)
            if not skills.running:
                break
            if skills.session is not session:
                raise RuntimeError(f"{skills.scene}: session changed during {title}")
            if skills.scene == "pen_spin" and index == 0 and session.tick >= SPIN_TICKS:
                break
            if title == "Run All":
                actions = metrics.setdefault("actions", [])
                if skills.index == len(actions):
                    actions.append(session.task.actions[skills.index])
            if skills.scene == "assembly_bench":
                touch = skills.touch
                target = session.task.targets[index]
                if touch.selected_target != target or touch.sensor is not session.task.sensor:
                    raise RuntimeError(f"Tactile panel not following {target}")
                hand = "left" if index == 0 else "right"
                samples = touch.sensor.hands[hand].pressure.samples
                counts = metrics.setdefault("panel_contact_frames", {})
                counts[target] = counts.get(target, 0) + int(samples.max() > 0)
            if frame % 150 == 0:
                print("FRAME", skills.scene, frame, skills.status.text, flush=True)
            yield 1 / FPS
        else:
            raise RuntimeError(f"{skills.scene}: {title} timed out ({skills.status.text})")
        verify_step(skills, session, index, title, metrics)
        steps.append(title)
        print("PASS", skills.scene, title, skills.status.text, flush=True)
        if skills.scene == "pen_spin" and index == 0:
            # Go straight into the Stop command without extra live ticks between actions.
            continue
        for _ in range(17 if len(steps) == len(recipe.actions) else 10):
            yield 1 / FPS


def contact_sheet(video, task, frames):
    """Decode the final stream once. Preserve the entire window under each caption."""
    import imageio_ffmpeg

    samples = [round((frames - 1) * p / 100) for p in PERCENTAGES]
    stream = imageio_ffmpeg.read_frames(
        str(video),
        input_params=["-threads", "4", "-xerror"],
        output_params=["-threads", "2"],
    )
    with closing(stream) as reader:
        meta = next(reader)
        if meta["fps"] != FPS or meta["codec"] != "h264":
            raise RuntimeError(f"Unexpected encoding: {meta}")
        w, h = meta["size"]
        sheet = Image.new("RGB", (2 * w, 2 * (h + 36)), "#142335")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=21)
        count = 0
        for count, data in enumerate(reader, 1):
            image = Image.frombytes("RGB", (w, h), data)
            preview = image.reduce(16).convert("L")
            if preview.getextrema()[1] < 16:
                raise RuntimeError(f"{task}: black frame {count}")
            # The UI can remain fully visible even if the scene is blank.
            x, y = preview.size
            lo, hi = preview.crop((x // 10, y // 5, 3 * x // 5, 3 * y // 4)).getextrema()
            if hi - lo < 6:
                raise RuntimeError(f"{task}: blank viewport at frame {count}")
            for i, sample in enumerate(samples):
                if count == sample + 1:
                    x, y = (i % 2) * w, (i // 2) * (h + 36)
                    sheet.paste(image, (x, y + 36))
                    label = f"{task}    {PERCENTAGES[i]}%    {sample / FPS:.2f} s    frame {count}"
                    draw.text((x + 10, y + 4), label, fill="white", font=font)
        if count != frames or not count or abs(meta["duration"] - frames / FPS) > 1 / FPS:
            raise RuntimeError(f"{task}: decoded {count} frames, expected {frames}")
        return sheet


class Capture:
    pip = None

    def __init__(self, app, folder, names, work, *, pip_controller=None):
        from omni.kit.renderer_capture import acquire_renderer_capture_interface

        self.app = app
        self.renderer = acquire_renderer_capture_interface()
        self.pip = pip_controller
        self.image = Path(work).resolve() / "frame.png"
        self.folder = folder
        self.names = iter(names)
        self.name = next(self.names)
        self.writer = None
        self.clock = 0.0
        self.warmup = 0
        self.render_waits = []

    def wait_for_viewport(self, viewport):
        """Let the RTX pipeline retire the last pose before copying the UI."""
        completed = 0

        def on_render(_viewport):
            nonlocal completed
            completed += 1

        subscription = viewport.subscribe_to_frame_change(on_render)
        # Kit also invokes this callback once at subscription with the old image.
        completed = 0
        pending = self.pip is not None and self.pip.active
        # The RGB annotator can retain one result across several viewport
        # callbacks. Drain the pose change, and allow extra time for a lens cut.
        publish_after = 10 if pending and self.pip.view_changed else 8
        capture_after = 5
        try:
            for updates in range(1, 65):
                self.app.update()
                if pending:
                    if completed >= publish_after and self.pip.publish():
                        # Wait for the provider upload and the subsequent UI
                        # draw, even when RGB became ready late. No skill tick.
                        capture_after = completed + 2
                        pending = False
                    continue
                if completed >= capture_after:
                    self.render_waits.append(updates)
                    return
            raise RuntimeError(
                "Timed out waiting for PiP"
                if pending
                else "Timed out waiting for the active viewport"
            )
        finally:
            del subscription

    def close(self):
        if self.writer:
            self.writer.close()
            self.writer = None

    def write(self):
        import imageio_ffmpeg

        self.renderer.wait_async_capture()
        with Image.open(self.image) as frame:
            image = frame.convert("RGB")
        self.image.unlink()
        if image.size != WINDOW:
            raise RuntimeError(f"Unexpected window size: {image.size}")
        if self.writer is None:
            self.path = self.folder / (self.name + ".partial.mp4")
            self.writer = imageio_ffmpeg.write_frames(
                str(self.path),
                image.size,
                fps=FPS,
                codec="libx264",
                quality=8,
                output_params=[
                    "-movflags",
                    "+faststart",
                    "-preset",
                    "veryfast",
                    "-threads",
                    "4",
                ],
                macro_block_size=2,
            )
            self.writer.send(None)
        self.writer.send(image.tobytes())

    def finish(self, skills):
        self.close()
        frames = len(self.render_waits)
        if self.pip is not None and self.pip.enabled and self.pip.available:
            ranges = self.metrics["pip"]["frame_ranges"]
            if not ranges or (self.pip.mode == "always" and ranges != [[1, frames]]):
                raise RuntimeError(f"{self.name}: missing {self.pip.mode} PiP frames")
        sheet = contact_sheet(self.path, self.name, frames)
        report = {
            "task": self.name,
            "success": True,
            "camera": self.camera,
            "steps_executed": self.steps,
            "frames": frames,
            "fps": FPS,
            "duration_s": frames / FPS,
            "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
            "status": skills.status.text,
            "metrics": self.metrics,
            "render_waits_summary": {
                "min": min(self.render_waits),
                "max": max(self.render_waits),
                "mean": sum(self.render_waits) / frames,
            },
            "runtime_s": round(perf_counter() - self.started, 3),
        }
        metadata = json.dumps(
            report, indent=2, ensure_ascii=False, allow_nan=False, default=lambda x: x.tolist()
        )
        sheet.save(self.folder / f"{self.name}_sheet.jpg", quality=94, subsampling=0)
        (self.folder / f"{self.name}.json").write_text(metadata + "\n", encoding="utf8")
        self.path.replace(self.folder / f"{self.name}.mp4")
        print("CAPTURED", self.name, frames, report["runtime_s"], flush=True)
        self.name = next(self.names, None)
        self.warmup = 0
        self.render_waits = []
        return self.name is not None

    def __call__(self, skills, switch, selection, scenes):
        from omni.kit.viewport.utility import get_active_viewport

        if skills.scene != self.name:
            if self.warmup:
                raise RuntimeError(f"Scene changed while recording {self.name}")
            selection.as_int = next(i for i, s in enumerate(scenes) if s.stem == self.name)
            return True
        self.warmup += 1
        viewport = get_active_viewport()
        if self.warmup == 3:
            self.started = perf_counter()
            switch("Tactile")
            recipe = ALL_RECIPES[self.name]
            # With a PiP controller, Viewer.load owns the fixed full-arm camera.
            self.camera = (
                str(viewport.camera_path)
                if self.pip is not None
                else choose_camera(skills.stage, viewport, recipe)
            )
            configure(skills, recipe)
            self.metrics, self.steps = {}, []
            if self.pip is not None:
                self.metrics["fixed_view"] = camera_state(skills.stage, self.camera)
                self.metrics["pip"] = {
                    "mode": self.pip.mode,
                    "label": self.pip.spec.label,
                    "frame_ranges": [],
                }
            if self.camera == DETAIL and recipe.detail_focal_length is not None:
                lens = skills.stage.GetPrimAtPath(DETAIL).GetAttribute("focalLength").Get()
                if lens != recipe.detail_focal_length:
                    raise RuntimeError(f"{self.name}: unexpected Detail focal length {lens}")
                self.metrics["detail_focal_length"] = lens
            if self.camera == DETAIL and recipe.detail_view is not None:
                self.metrics["detail_view"] = recipe.detail_view
            if self.camera == "/OmniverseKit_Persp":
                camera = skills.stage.GetPrimAtPath(self.camera)
                self.metrics["perspective_focal_length"] = camera.GetAttribute("focalLength").Get()
            self.timeline = play(skills, recipe, self.metrics, self.steps)
        if self.warmup < 16:
            return True
        if str(viewport.camera_path) != self.camera:
            raise RuntimeError(f"{self.name}: unexpected camera {viewport.camera_path}")
        if self.render_waits:
            self.write()
        check_status(skills)
        dt = next(self.timeline, None)
        if dt is None:
            return self.finish(skills)
        self.clock += dt
        self.wait_for_viewport(viewport)
        if (
            self.pip is not None
            and camera_state(skills.stage, self.camera) != self.metrics["fixed_view"]
        ):
            raise RuntimeError(f"{self.name}: main camera moved during recording")
        if self.pip is not None and self.pip.active:
            ranges = self.metrics["pip"]["frame_ranges"]
            frame = len(self.render_waits)
            if ranges and ranges[-1][1] == frame - 1:
                ranges[-1][1] = frame
            else:
                ranges.append([frame, frame])
        self.renderer.capture_next_frame_swapchain(str(self.image))
        return True


def record(app, args):
    import revobench
    from revobench import skills, viewer

    folder = Path(revobench.__file__).with_name("scenes")
    scenes = [folder / (name + ".usda") for name in args.scenes]
    print("SOURCE", folder, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        pip = viewer.PipController(args.pip)
        capture = Capture(app, args.output, args.scenes, work, pip_controller=pip)
        try:
            with patch.object(skills, "monotonic", lambda: capture.clock):
                viewer.run(app, scenes, 0, on_frame=capture, pip_controller=pip)
            if capture.name is not None:
                raise RuntimeError(f"Viewer closed during {capture.name}")
        finally:
            capture.close()


def main(argv=None, *, tabletop=False):
    args = parse_args(argv, tabletop=tabletop)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "hide_ui": False,
            "multi_gpu": False,
            "active_gpu": args.gpu,
            "physics_gpu": 0,
            "window_width": WINDOW[0],
            "window_height": WINDOW[1],
            "width": 1160,
            "height": 760,
            "extra_args": [
                "--/app/viewport/grid/enabled=false",
                "--/plugins/carb.tasking.plugin/threadCount=8",
                "--/plugins/omni.tbb.globalcontrol/maxThreadCount=8",
                "--/app/runLoops/main/rateLimitEnabled=false",
            ],
        }
    )
    try:
        record(app, args)
    except Exception:
        traceback.print_exc()
        app.app.post_quit(1)
        app.update()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
