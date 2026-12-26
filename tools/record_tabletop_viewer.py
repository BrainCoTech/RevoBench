"""Capture the actual Public Viewer, including its live tactile panel, in Kit."""

import argparse
import hashlib
import json
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch

import imageio_ffmpeg
from PIL import Image

import revobench


class Capture:
    """One Kit swapchain frame per pair of 60 Hz Skills ticks."""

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
        self.frame = 0
        self.done = 0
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
        self.renderer.wait_async_capture()
        with Image.open(self.image) as frame:
            image = frame.convert("RGB")
        self.image.unlink()
        if self.writer is None:
            self.path = self.folder / (self.name + ".partial.mp4")
            self.writer = imageio_ffmpeg.write_frames(
                str(self.path),
                image.size,
                fps=30,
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

    def finish(self):
        self.close()
        dest = self.folder / (self.name + ".mp4")
        self.path.replace(dest)
        report = {
            "task": self.name,
            "success": True,
            "frames": self.frame - 16,
            "steps": len(self.session.task.frames),
            "app_updates_per_frame": self.render_waits,
            "metrics": self.session.task.result,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
        }
        dest.with_suffix(".json").write_text(
            json.dumps(report, indent=2, default=float), encoding="utf8"
        )
        print("CAPTURED", self.name, self.frame, self.session.task.result, flush=True)
        self.name = next(self.names, None)
        self.render_waits = []
        self.frame = self.done = 0
        return self.name is not None

    def __call__(self, skills, switch, selection, scenes):
        from omni.kit.viewport.utility import get_active_viewport

        if skills.scene != self.name:
            selection.as_int = next(i for i, s in enumerate(scenes) if s.stem == self.name)
            return True
        self.frame += 1
        if self.frame == 3:
            switch("Tactile")
            get_active_viewport().camera_path = "/World/Detail"
        if self.frame < 16:
            return True
        if self.frame > 16:
            self.write()
        if self.frame == 26:
            skills.start(0)
            self.session = skills.session
            if self.session is None:
                raise RuntimeError(skills.status.text)
            # start() schedules the first tick at the current time.
            self.clock += 1 / 60 + 1e-6
        elif self.frame > 26:
            self.clock += 1 / 30
            if not skills.running:
                if not self.session.task.result or skills.index != 1:
                    raise RuntimeError(skills.status.text)
                self.done += 1
            if self.done >= 17:
                return self.finish()
        # Kit presents the viewport a few renders behind immediate-mode UI.
        # Flush those renders while keeping the Skills clock, simulation and
        # sensor history frozen. Capture the entire native swapchain together.
        self.wait_for_viewport(get_active_viewport())
        self.renderer.capture_next_frame_swapchain(str(self.image))
        return True


def record(app, args):
    from revobench import skills, viewer
    from revobench.tabletop import TASKS

    names = args.scenes or list(TASKS)
    if set(names) - TASKS.keys():
        raise ValueError("Unknown tabletop scene")
    folder = Path(revobench.__file__).with_name("scenes")
    scenes = [folder / (name + ".usda") for name in names]
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as work:
        capture = Capture(app, args.output, names, work)
        try:
            with patch.object(skills, "monotonic", lambda: capture.clock):
                viewer.run(app, scenes, 0, on_frame=capture)
            if capture.name is not None:
                raise RuntimeError("Viewer closed during recording")
        finally:
            capture.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*")
    parser.add_argument("--output", type=Path, default=Path("build/tabletop/viewer"))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "hide_ui": False,
            "multi_gpu": False,
            "active_gpu": args.gpu,
            "physics_gpu": 0,
            "window_width": 1680,
            "window_height": 1050,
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
