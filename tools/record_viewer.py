"""Record verified Public Viewer skills with their native Tactile and Skills UI.

Run in the Isaac Sim Python environment with imageio-ffmpeg installed, e.g.
    python tools/record_viewer.py make_burger assembly_bench coin_roll --gpu 6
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
    "precision_weighing": Recipe(("Execute",), ("50",), detail_focal_length=12),
    # At peak lift the thumb rises above the tong plunger.
    "bun_weighing": Recipe(("Execute", "Add One", "Remove One"), ("36",), detail_focal_length=15),
    "desk_organization": Recipe(("Run All",)),
    # The Detail crop cuts through the near lettuce plate and the resting hands.
    "make_burger": Recipe(("Run All",), detail=False),
    "fruit_basket": Recipe(("Fill Basket",)),
    # The lifting hand rises above even a wide Detail view during the carry.
    "lift_bucket": Recipe(("Carry Bucket",), detail=False),
    "marker_capping": Recipe(("Cap & Store",)),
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
    "kitchen": Recipe(("Move Potato", "Move Meat 1", "Move Meat 2")),
    "lift_pot_lid": Recipe(("Lift Lid", "Lower Lid")),
    "open_book": Recipe(("Take Book", "Set Down", "Open"), detail_focal_length=21),
    "sop_lab_pipetting": Recipe(("Pick Up", "Press", "Dock")),
    "insert_pipette": Recipe(("Insert Pipette",), detail_focal_length=16),
    "install_dimm_power_on": Recipe(("Install DIMM", "Power On")),
    "swap_dslr_lens": Recipe(("Remove 50mm", "Mount 85mm")),
    "type_text": Recipe(("Type",), ("RevoBench",)),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*", help="Scene names in recording order (default: all)")
    parser.add_argument("--output", type=Path, default=Path("build/viewer"))
    parser.add_argument("--gpu", type=int, default=0, help="Kit/Vulkan physical GPU index")
    args = parser.parse_args(argv)
    args.scenes = args.scenes or list(RECIPES)
    unknown = set(args.scenes) - RECIPES.keys()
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
            from pxr import Gf, Sdf, Usd

            # Viewer.load replaces the sublayers on scene changes. Keep the
            # camera overrides separate from the motion layer that Skills clears.
            lens = Sdf.Layer.CreateAnonymous("recording_lens")
            stage.GetSessionLayer().subLayerPaths.insert(0, lens.identifier)
            with Usd.EditContext(stage, lens):
                focal = recipe.detail_focal_length
                if focal is not None and not camera.GetAttribute("focalLength").Set(focal):
                    raise RuntimeError("Could not set Detail focal length")
                if recipe.detail_view is not None:
                    eye, target = recipe.detail_view
                    view = Gf.Matrix4d().SetLookAt(
                        Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d.ZAxis()
                    )
                    if not camera.GetAttribute("xformOp:transform").Set(view.GetInverse()):
                        raise RuntimeError("Could not set Detail transform")
        viewport.camera_path = DETAIL
    return str(viewport.camera_path)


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
    if skills.running:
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
        else:
            skills.start(index)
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
    elif scene in ("bun_weighing", "precision_weighing"):
        expected = (36, 50, 36)[index] if scene == "bun_weighing" else 50
        require(
            "Stable" in status and task.grams == expected and abs(task.result - expected) <= 0.25
        )
        if scene == "bun_weighing":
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
    def __init__(self, app, folder, names, work):
        from omni.kit.renderer_capture import acquire_renderer_capture_interface

        self.app = app
        self.renderer = acquire_renderer_capture_interface()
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
        try:
            for updates in range(1, 65):
                self.app.update()
                if completed >= 5:
                    self.render_waits.append(updates)
                    return
            raise RuntimeError("Timed out waiting for the active viewport")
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
        metadata = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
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
            recipe = RECIPES[self.name]
            self.camera = choose_camera(skills.stage, viewport, recipe)
            configure(skills, recipe)
            self.metrics, self.steps = {}, []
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
        capture = Capture(app, args.output, args.scenes, work)
        try:
            with patch.object(skills, "monotonic", lambda: capture.clock):
                viewer.run(app, scenes, 0, on_frame=capture)
            if capture.name is not None:
                raise RuntimeError(f"Viewer closed during {capture.name}")
        finally:
            capture.close()


if __name__ == "__main__":
    args = parse_args()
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
