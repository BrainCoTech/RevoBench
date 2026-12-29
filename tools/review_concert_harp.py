"""Collect one live Canon performance in Isaac Sim and export its evidence."""

import argparse
import json
from pathlib import Path

import numpy as np

VIEWS = {
    84: ("Ready", 8, 24),
    558: ("PrePluck", 5, 21),
    811: ("Pluck", 4, 18),
    826: ("Closure", 4, 18),
}


def capture_setup(app, stage):
    import omni.replicator.core as rep
    from PIL import Image
    from pxr import Gf, Usd, UsdGeom

    from revobench.tabletop.concert_harp_model import KNOT, Y

    with Usd.EditContext(stage, stage.GetSessionLayer()):
        cam = UsdGeom.Camera.Define(stage, "/Review")
        cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 500))
        cam.CreateHorizontalApertureAttr(24)
        cam.CreateVerticalApertureAttr(15)
        lens = cam.CreateFocalLengthAttr(21)
        matrix = cam.AddTransformOp()
    product = rep.create.render_product("/Review", (1600, 1000), render_vars=["LdrColor"])
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product.path)
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0)

    def shot(path, key, offset=None, centre=None):
        if offset is None:
            source = UsdGeom.Camera.Get(stage, "/World/" + key)
            transform = source.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            focal = source.GetFocalLengthAttr().Get()
        else:
            side, k = offset
            sign = 2 * side - 1
            focus = np.array([0.0, Y[k], KNOT[k] + (-0.038, 0.04)[side]])
            eye = focus + np.array([-sign * 0.245, 0.352, 0.11])
            target = focus + np.array(
                [sign * 0.051, 0.057 if k == 24 else -0.038, -0.060 if k == 24 else 0.022]
            )
            focal = 24.0
            if key.endswith("Hand"):
                target = centre
                eye = centre + [sign * 0.365, 0.36, 0.133]
                focal = 26.0
            elif key.endswith("Arch"):
                # Look down the plane of flexion to show fingertip-to-palm travel.
                target = centre
                eye = centre + [sign * 0.065, 0.196, 0.36]
                focal = 27.0
            elif key.endswith("Curl"):
                target = centre
                eye = centre + [sign * 0.09, 0.255, -0.249]
                focal = 23.0
            transform = (
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
                .GetInverse()
            )
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            matrix.Set(transform)
            lens.Set(focal)
        product.hydra_texture.set_updates_enabled(True)
        for _ in range(24):
            app.update()
        frame = rgb.get_data()
        if frame.shape[:2] != (1000, 1600) or np.std(frame[:, :, :3]) < 5:
            raise RuntimeError(f"Missing RGB for {path}")
        Image.fromarray(frame[:, :, :3]).save(path)
        print(path, flush=True)
        product.hydra_texture.set_updates_enabled(False)

    return shot, product, rgb


def single_string(output):
    """Bench test only. Load the final harp without the robot and excite one string."""
    import omni.physx
    from omni.physics import tensors
    from pxr import Usd, UsdGeom, UsdUtils

    from revobench.tabletop.concert_harp import ConcertHarp
    from revobench.tabletop.concert_harp_model import HZ, STRINGS, TASK
    from revobench.tabletop.safety import require

    models = Path(__file__).resolve().parents[1] / "src" / "revobench" / "models"
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().subLayerPaths = [
        str(models / f"{name}_physics.usdc") for name in (ConcertHarp.robot, TASK)
    ]
    stage.OverridePrim("/revotron_bimanual").SetActive(False)
    cache = UsdUtils.StageCache.Get()
    sid = cache.Insert(stage)
    sim = omni.physx.get_physx_simulation_interface()
    require(not sim.get_attached_stage(), "Stop the timeline before the single-string test")
    try:
        sim.attach_stage(sid.ToLongInt())
        sim.simulate(1 / HZ, 0)
        sim.fetch_results()
        view = tensors.create_simulation_view("numpy", sid.ToLongInt())
        bodies = view.create_rigid_body_view("/Objects/string_*")
        paths = list(bodies.prim_paths)
        k = 13
        lower, upper = [paths.index("/Objects/" + s) for s in STRINGS[2 * k : 2 * k + 2]]
        force = np.array([[0.9, 0, 0]], np.float32)
        selected = view.create_rigid_body_view(paths[lower])
        index = np.zeros(1, np.int32)
        samples = []
        for step in range(HZ):
            if step < 40:
                selected.apply_forces(force, index, True)
            sim.simulate(1 / HZ, (step + 1) / HZ)
            sim.fetch_results()
            samples.append(bodies.get_transforms()[:, 0].astype(float) * 2000)
    finally:
        if sim.get_attached_stage() == sid.ToLongInt():
            sim.detach_stage()
        cache.Erase(sid)
    offsets = np.asarray(samples)
    pair = offsets[:, [lower, upper]]
    rest = np.delete(offsets, [lower, upper], axis=1)
    result = dict(
        hz=HZ,
        source="0.9 N applied at lower span centre for 40 steps, then free",
        string=k,
        max_mm=float(pair.max()),
        reverse_mm=float(pair[40:].min()),
        at_release_mm=float(pair[39, 0]),
        seam_error_mm=float(abs(pair[:, 0] - pair[:, 1]).max()),
        final_mm=float(abs(pair[-30:]).max()),
        rebound_m_s=float(-np.diff(pair[39:, 0]).min() * HZ / 1000),
        other_strings_mm=float(abs(rest).max()),
    )
    result["passed"] = (
        2 < result["max_mm"] < 10
        and result["reverse_mm"] < -0.3
        and result["seam_error_mm"] < 0.1
        and result["final_mm"] < 0.05
        and result["other_strings_mm"] < 0.05
    )
    np.savetxt(output / "phase0.csv", pair, delimiter=",", header="lower_mm,upper_mm")
    (output / "phase0.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Single string", result, flush=True)
    require(result["passed"], "Single-string test failed")


def collect(app, output, frames):
    import omni.usd
    from pxr import Sdf, UsdGeom
    from revosim.resources import FINGERS

    from revobench.contact import Contact
    from revobench.physics import Manipulation, matrices
    from revobench.tabletop import PAIRS
    from revobench.tabletop.concert_harp import ConcertHarp
    from revobench.tabletop.concert_harp_model import SIDES, TASK

    ctx = omni.usd.get_context()
    stage = ctx.get_stage()
    edits = Sdf.Layer.CreateAnonymous("motion")
    scene = Path(__file__).resolve().parents[1] / "src" / "revobench" / "scenes" / (TASK + ".usda")
    layer = Sdf.Layer.FindOrOpen(str(scene))
    stage.GetSessionLayer().subLayerPaths = [edits.identifier, layer.identifier]
    textures = {
        a.Get().resolvedPath
        for p in stage.Traverse()
        if str(p.GetPath()).startswith("/World/Robot/")
        for a in p.GetAttributes()
        if a.GetName() == "inputs:file" and a.Get()
    }
    if len(textures) != 20 or not all(Path(path).is_file() for path in textures):
        raise RuntimeError("Expected all 20 RevoTron textures before rendering")
    app.update()
    if frames:
        shot, product, rgb = capture_setup(app, stage)

    sensor = Contact(stage)
    targets = tuple(
        tuple(stage.GetPrimAtPath("/World/Objects/" + n) for n in names)
        for names in PAIRS[ConcertHarp.target]
    )
    sensor.bind(targets)
    bot = Manipulation(stage, edits, TASK, ConcertHarp)
    try:
        task = bot.task
        measured, channels, clocks, counters, matrix_errors = [], [], [], [], []
        regions = []
        for side in SIDES:
            pad = sensor.hands[side].pressure
            labels = np.empty(451, dtype="U16")
            labels[pad.channel] = pad.regions
            regions.append(labels)
        prims = [attr.GetPrim() for attr in task.visuals]
        robots = [attr.GetPrim() for attr in bot.links.values()]
        for tick in range(1, len(task.plan) + 1):
            task.step()
            bot.show()
            cache = UsdGeom.XformCache()
            readings = sensor.read(cache)
            clocks.append(bot.clock)
            counters.append([sensor.hands[s].env.common_step_counter for s in SIDES])
            channels.append([readings[s][2] for s in SIDES])
            observed = np.array(
                [np.asarray(cache.GetLocalToWorldTransform(p)).T for p in prims + robots]
            )
            expected = matrices(np.vstack([task.samples[-1], task.links[-1][list(bot.links)]]))
            matrix_errors.append(np.max(np.abs(observed - expected)))
            row = []
            for side, labels in zip(SIDES, regions, strict=True):
                depth, marker, pressure = readings[side]
                samples = np.array([pressure[labels == f + "_tip"].max() for f in FINGERS])
                row.append(
                    np.stack(
                        [
                            depth.max(axis=(1, 2)) * 1000,
                            np.linalg.norm(marker, axis=-1).max(axis=1) * 1000,
                            samples,
                        ],
                        axis=-1,
                    )
                )
            measured.append(row)
            if tick % 100 == 0:
                print("MT", tick, np.array(measured).max(axis=(0, 2)), flush=True)
            if frames and (tick in VIEWS or tick == len(task.plan)):
                label, left, right = VIEWS.get(tick, ("Final", 8, 15))
                if label == "Final":
                    shot(output / "Final.png", "Overview")
                    views = ("Arch",)
                else:
                    for name in ("Overview", "Profile"):
                        shot(output / f"{label}_{name}.png", name)
                    views = ("Pluck", "Hand", "Arch")
                    if label in ("Pluck", "Closure"):
                        views += ("Curl",)
                for side, k in enumerate((left, right)):
                    links = [
                        j
                        for j, link in enumerate(task.names)
                        if link.startswith(SIDES[side] + "_")
                        and link.endswith(("hand_base_link", "_MCP_Link", "_DIP_Link"))
                    ]
                    centre = task.links[-1][links, :3].mean(axis=0).astype(float)
                    for view in views:
                        name = SIDES[side].title() + view
                        shot(output / f"{label}_{name}.png", name, (side, k), centre)
        data = task.trace()
        contacts = json.dumps(data.pop("contacts"), separators=(",", ":"))
        np.savez_compressed(output / "trace.npz", **data, contacts=contacts)
        np.savez_compressed(
            output / "physics.npz",
            clock=np.arange(1, bot.clock + 1),
            targets=task.plan,
            mt=np.asarray(measured),
            mt_steps=clocks,
            mt_counters=counters,
            matrix_errors=matrix_errors,
            pressure=channels,
            regions=regions,
            targets_mt=[[str(b.GetPath()) for b in hand] for hand in targets],
            names=data["names"],
            links=data["links"],
            poses=data["poses"],
            velocities=data["velocities"],
            contacts=contacts,
        )
    finally:
        bot.close()
        if frames:
            rgb.detach(product.path)
            product.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--soundbank", type=Path)
    parser.add_argument("--render-gpu", type=int, default=0, help="RTX device for review stills")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--frames", action="store_true")
    mode.add_argument("--single-string", action="store_true", help="Run the bench test only")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "active_gpu": args.render_gpu,
            "physics_gpu": 0,
            "extra_args": [
                "--/app/viewport/grid/enabled=false",
                "--/plugins/carb.tasking.plugin/threadCount=8",
                "--/plugins/omni.tbb.globalcontrol/maxThreadCount=8",
            ],
        }
    )
    try:
        if args.single_string:
            single_string(args.output)
            return
        from revobench.tabletop.concert_harp_audio import export

        collect(app, args.output, args.frames)
        export(
            args.output / "trace.npz", args.output / "concert_harp_canon_in_d.wav", args.soundbank
        )
        from revobench.tabletop.verify_concert_harp import recheck

        result = recheck(args.output, args.soundbank)
        (args.output / "metrics.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf8"
        )
        print("Performance saved", result, flush=True)
    finally:
        app.close()


if __name__ == "__main__":
    main()
