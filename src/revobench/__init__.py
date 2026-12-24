"""Explore RevoBench scenes in Isaac Sim."""

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROBOT = "/World/Robot/Model"


def input_font(directory):
    # Kit builds the glyph atlas at startup, before any scene is selected.
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if not font.is_file():
        return []
    region = Path(directory) / "cjk.txt"
    ranges = [(0x3000, 0x3100), (0x4E00, 0xA000), (0xFF01, 0xFF61)]
    region.write_text(
        "".join(chr(i) for start, end in ranges for i in range(start, end)), encoding="utf-8"
    )
    return [
        f"--/app/font/customFontPath={font}",
        f"--/app/font/customRegionFiles=[{region}]",
        "--/app/font/overresolutionSize=32",
    ]


def main():
    parser = argparse.ArgumentParser(prog="revobench")
    view = parser.add_subparsers(required=True).add_parser(
        "visualize", help="Open the native RevoBench viewer"
    )
    options = view.add_mutually_exclusive_group()
    options.add_argument("--list", action="store_true", help="List available scenes")
    options.add_argument(
        "--task", default="install_dimm_power_on", help="Initial scene (default: %(default)s)"
    )
    args = parser.parse_args()
    scenes = sorted(Path(__file__).with_name("scenes").glob("*.usda"))
    names = [path.stem for path in scenes]
    if args.list:
        print(*names, sep="\n")
        return
    if args.task not in names:
        view.error(f"Unknown scene {args.task!r}. Run 'revobench visualize --list'.")
    if not os.getenv("DISPLAY"):
        view.error("Launch Isaac Sim from a terminal in your Ubuntu desktop session.")

    try:
        from isaacsim import SimulationApp
    except ImportError as exc:
        view.error(f"Activate the Isaac Sim Python environment first. {exc}")

    with TemporaryDirectory(prefix="revobench-") as directory:
        options = [
            # Keep the three camera textures in sync with Kit's UI on a single GPU.
            "--/exts/omni.kit.renderer.core/present/enabled=true",
            "--/app/viewport/grid/enabled=false",
            "--/ext/omni.kit.mainwindow/backgroundColor=0xFFF2E7DF",
            "--/app/runLoops/main/rateLimitEnabled=false",
            *input_font(directory),
        ]
        app = SimulationApp({"headless": False, "multi_gpu": False, "extra_args": options})
        try:
            # Kit provides the UI modules after SimulationApp starts.
            from .viewer import run

            run(app, scenes, names.index(args.task))
        finally:
            app.close()
