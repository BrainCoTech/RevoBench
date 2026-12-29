"""Capture a complete performance with the native Kit viewport and RevoSim MT.

Run this script in Isaac Sim Python with --drop, then without a mode flag for
the live performance, then with --stills for the detached viewport review.
For a read-only offline check, run python -m revobench.tabletop.verify_drumkit
with the capture directory as its sole argument.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1] / "src/revobench"


def drop(out):
    """Release two unpowered sticks above each pair. Copy only the scene settings."""
    import omni.physx
    from omni.physics import tensors
    from pxr import Gf, PhysicsSchemaTools, Sdf, Usd, UsdGeom, UsdUtils

    from revobench.tabletop.drumkit_motion import BODIES, HZ, KIT, STICKS, TIP
    from revobench.tabletop.safety import RIGID_MM, require

    sim = omni.physx.get_physx_simulation_interface()
    robot = Usd.Stage.Open(str(ROOT / "models/tabletop_revotron_physics.usdc"))
    metrics, loaded = {}, {}
    for offset in (2, 4):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        stage.GetRootLayer().subLayerPaths = [str(ROOT / "models/drumkit_physics.usdc")]
        Sdf.CopySpec(robot.Flatten(), "/Physics", stage.GetRootLayer(), "/Physics")
        for i, stick in enumerate(STICKS):
            piece = BODIES[offset + i]
            pos, _radius, tilt, *_ = KIT[piece]
            base = Rotation.from_euler("x", tilt, degrees=True)
            strike = [0.028, 0.0, 0.0] if offset == 2 else [0.095, -0.084, -0.026]
            rot = Rotation.from_euler("x", -180, degrees=True)
            start = pos + base.apply(strike) + [0, 0, 0.016] - rot.apply([0, 0, TIP])
            matrix = Gf.Matrix4d(1).SetRotate(Gf.Matrix3d(rot.as_matrix().T.tolist()))
            stage.GetPrimAtPath("/" + stick).GetAttribute("xformOp:transform").Set(
                matrix.SetTranslateOnly(Gf.Vec3d(*start))
            )
        sid = UsdUtils.StageCache.Get().Insert(stage)
        try:
            sim.attach_stage(sid.ToLongInt())
            rows, contacts = [], []
            for k in range(155):
                sim.simulate(1 / HZ, k / HZ)
                sim.fetch_results()
                if not k:
                    view = tensors.create_simulation_view("numpy", sid.ToLongInt())
                    bodies = [view.create_rigid_body_view("/" + b) for b in BODIES]
                rows.append(np.array([b.get_transforms()[0] for b in bodies]))
                heads, data = sim.get_contact_report()
                for h in heads:
                    a, b = [
                        str(PhysicsSchemaTools.intToSdfPath(x)).split("/")[-1]
                        for x in (h.actor0, h.actor1)
                    ]
                    for j in range(
                        h.contact_data_offset,
                        h.contact_data_offset + h.num_contact_data,
                    ):
                        c = data[j]
                        imp = abs(np.dot(c.normal, c.impulse))
                        if imp or c.separation < 0:
                            contacts.append(
                                (k, a, b, float(imp), float(-1000 * c.separation))
                            )
            rows = np.array(rows)
            np.savez_compressed(
                out / f"drop_{offset}.npz", poses=rows, contacts=contacts
            )
            for i, stick in enumerate(STICKS):
                name = BODIES[offset + i]
                pos, _, tilt, *_ = KIT[name]
                rest = Rotation.from_euler("x", tilt, degrees=True)
                p = rows[:, offset + i]
                hits = [
                    c for c in contacts if {c[1], c[2]} == {stick, name} and c[3] > 0
                ]
                require(hits, f"No drop contact on {name}")
                first = hits[0][0]
                angle = (rest.inv() * Rotation.from_quat(p[:, 3:])).as_rotvec()
                response = (
                    rest.inv().apply(pos - p[:, :3])[:, 2] * 1000
                    if offset == 2
                    else np.rad2deg(np.linalg.norm(angle, axis=1))
                )
                peak = first + np.argmax(response[first:])
                loaded[name] = p[peak].copy()
                depth = max(c[4] for c in contacts if stick in c[1:3])
                metrics[name] = {
                    "first": first,
                    "peak_step": int(peak),
                    "peak": float(response[peak]),
                    "units": "mm" if offset == 2 else "degrees",
                    "maximum_depth_mm": depth,
                    "normal_impulse_ns": hits[0][3],
                    "tilt_axis_deg": np.rad2deg(abs(angle).max(axis=0)).tolist(),
                    "max_speed_mps": float(
                        np.linalg.norm(np.diff(rows[:, i, :3], axis=0), axis=1).max()
                        * HZ
                    ),
                }
                print(name, metrics[name], flush=True)
        finally:
            sim.detach_stage()
            UsdUtils.StageCache.Get().Erase(sid)
    # A vertical drop leaves weight on the instrument. Measure unloaded return
    # independently, starting another free simulation at the observed deflection.
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    stage.GetRootLayer().subLayerPaths = [str(ROOT / "models/drumkit_physics.usdc")]
    Sdf.CopySpec(robot.Flatten(), "/Physics", stage.GetRootLayer(), "/Physics")
    for stick in STICKS:
        stage.GetPrimAtPath("/" + stick).SetActive(False)
    for name, p in loaded.items():
        matrix = Gf.Matrix4d(1).SetRotate(
            Gf.Matrix3d(Rotation.from_quat(p[3:]).as_matrix().T.tolist())
        )
        stage.GetPrimAtPath("/" + name).GetAttribute("xformOp:transform").Set(
            matrix.SetTranslateOnly(Gf.Vec3d(*p.astype(float)[:3]))
        )
    sid = UsdUtils.StageCache.Get().Insert(stage)
    try:
        sim.attach_stage(sid.ToLongInt())
        rows = []
        for k in range(HZ):
            sim.simulate(1 / HZ, k / HZ)
            sim.fetch_results()
            if not k:
                view = tensors.create_simulation_view("numpy", sid.ToLongInt())
                bodies = [view.create_rigid_body_view("/" + n) for n in loaded]
            rows.append(np.array([b.get_transforms()[0] for b in bodies]))
        rows = np.array(rows)
        np.savez_compressed(out / "unloaded.npz", poses=rows, names=list(loaded))
        for j, (name, m) in enumerate(metrics.items()):
            pos, _, tilt, *_ = KIT[name]
            rest = Rotation.from_euler("x", tilt, degrees=True)
            p = rows[:, j]
            signal = (
                rest.inv().apply(pos - p[:, :3])[:, 2:3] * 1000
                if j < 2
                else np.rad2deg((rest.inv() * Rotation.from_quat(p[:, 3:])).as_rotvec())
            )
            m["recovered"] = float(np.linalg.norm(signal[-1]))
            m["return_travel"] = float(np.linalg.norm(signal[0] - signal[-1]))
            m["final_drift"] = float(np.linalg.norm(signal[-1] - signal[-30]))
    finally:
        sim.detach_stage()
        UsdUtils.StageCache.Get().Erase(sid)
    (out / "phase0.json").write_text(json.dumps(metrics, indent=2))
    for name, m in metrics.items():
        require(
            0 < m["first"] and m["maximum_depth_mm"] <= RIGID_MM,
            f"Drop overlap on {name}",
        )
        require(
            m["peak"] > 0.01
            and m["return_travel"] > 0.05
            and m["final_drift"] < 0.01
            and m["max_speed_mps"] < 3,
            f"Unstable response on {name}",
        )
    return metrics


def viewer_stage():
    import omni.usd
    from pxr import Sdf

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    layer = Sdf.Layer.FindOrOpen(str(ROOT / "scenes/drumkit.usda"))
    edits = Sdf.Layer.CreateAnonymous("drumkit_motion")
    stage.GetSessionLayer().subLayerPaths = [edits.identifier, layer.identifier]
    return stage, edits


def perform(out, gpu):
    import torch
    import warp as wp
    from pxr import UsdGeom

    from revobench import contact
    from revobench.physics import Manipulation, matrices
    from revobench.tabletop.drumkit import Drumkit
    from revobench.tabletop.drumkit_audio import write_wav
    from revobench.tabletop.drumkit_motion import SIDES
    from revobench.tabletop.verify_drumkit import WAV, detect, recheck

    torch.cuda.set_device(gpu)
    contact.DEVICE = f"cuda:{gpu}"
    wp.set_device(contact.DEVICE)
    stage, edits = viewer_stage()
    robot = Manipulation(stage, edits, "drumkit", Drumkit)
    try:
        task = robot.task
        robot.show()
        sensor = contact.Contact(stage)
        sensor.bind(tuple(task.objs[:2]))
        mt = {
            k: []
            for k in ("depth_mm", "marker_mm", "pressure", "matrix_error", "steps")
        }
        regions = []
        for side in SIDES:
            p = sensor.hands[side].pressure
            labels = np.empty(451, dtype="U32")
            labels[p.channel] = p.regions
            regions.append(labels)
        targets = [sensor.surfaces[s].target.GetName() for s in SIDES]
        for tick in range(len(task.plan)):
            task.step()
            robot.show()
            cache = UsdGeom.XformCache()
            values = sensor.read(cache)
            depth, marker, pressure = zip(*(values[s] for s in SIDES), strict=True)
            mt["steps"].append(robot.clock - 1)
            mt["depth_mm"].append(np.max(depth, axis=(2, 3)) * 1000)
            mt["marker_mm"].append(np.linalg.norm(marker, axis=3).max(axis=2) * 1000)
            mt["pressure"].append(pressure)
            displayed = [
                np.asarray(cache.GetLocalToWorldTransform(p)).T for p in task.objs
            ]
            errors = [np.max(abs(displayed - matrices(task.poses)))]
            link_matrices = matrices(task.links[-1])
            for index, attr in robot.links.items():
                matrix = cache.GetLocalToWorldTransform(attr.GetPrim())
                errors.append(np.max(abs(np.asarray(matrix).T - link_matrices[index])))
            mt["matrix_error"].append(max(errors))
            if max(errors) >= 2e-6:
                raise RuntimeError(
                    f"Viewport transform mismatch at {tick}: {max(errors)}"
                )
            if tick % 100 == 0:
                print("MT tick", tick, mt["depth_mm"][-1], max(errors), flush=True)
        trace, physics = task.evidence()
    finally:
        robot.close()
    np.savez_compressed(out / "trace.npz", **trace)
    np.savez_compressed(
        out / "physics.npz", **physics, **mt, regions=regions, targets=targets
    )
    events = detect(trace["poses"], physics["pairs"], physics["contacts"])
    (out / "impacts.json").write_text(
        json.dumps([h.record() for h in events], indent=2)
    )
    write_wav(out / WAV, events)
    report = json.dumps(recheck(out), indent=2)
    (out / "metrics.json").write_text(report)
    print(report, flush=True)


def stills(app, out):
    """Inspect exact solver substeps in the Kit viewport, with no physics attached."""
    from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport
    from pxr import Gf, Sdf, Usd, UsdGeom

    from revobench import ROBOT
    from revobench.physics import matrices
    from revobench.tabletop.drumkit_motion import BODIES, FIRST, LEVER, SUBSTEPS, TIP

    stage, edits = viewer_stage()
    viewport = get_active_viewport()
    viewport.set_texture_resolution((1600, 1000))
    data = np.load(out / "trace.npz", allow_pickle=False)
    links, poses, names = data["links"], data["poses"], list(data["names"])
    robot = stage.GetPrimAtPath(ROBOT)
    inv = np.asarray(
        UsdGeom.XformCache().GetLocalToWorldTransform(robot).GetInverse()
    ).T
    events = json.loads((out / "impacts.json").read_text())
    snare = next(e for e in events if e["piece"] == "snare")
    crash = next(e for e in events if e["piece"] == "crash")
    nodes = {
        "Grip": 9 * SUBSTEPS - 1,
        "Upstroke": (FIRST - 10) * SUBSTEPS - 1,
        "Impact": snare["step"],
        "Crash": crash["step"],
        "Tom": next(e["step"] for e in events if e["piece"] == "floor_tom"),
        "Ride": next(e["step"] for e in events if e["piece"] == "ride"),
        "Final": len(links) - 1,
    }
    (out / "frames.json").write_text(json.dumps(nodes, indent=2))
    with Usd.EditContext(stage, edits):
        camera = UsdGeom.Camera.Define(stage, "/World/Review")
        camera.CreateHorizontalApertureAttr(24)
        camera.CreateVerticalApertureAttr(15)
        camera.CreateClippingRangeAttr((0.003, 100))
        lens = camera.CreateFocalLengthAttr(24)
        move = camera.AddTransformOp()
    viewport.camera_path = "/World/Review"
    for _ in range(15):
        app.update()

    def shot(name, eye, at, focal=24):
        with Usd.EditContext(stage, edits):
            lens.Set(focal)
            move.Set(
                Gf.Matrix4d()
                .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*at), Gf.Vec3d(0, 0, 1))
                .GetInverse()
            )
        for _ in range(16):
            app.update()
        path = out / (name + ".png")
        pending = out / (name + ".pending.png")
        pending.unlink(missing_ok=True)
        _capture = capture_viewport_to_file(viewport, str(pending.resolve()))
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            app.update()
            time.sleep(0.01)
            if pending.exists() and pending.stat().st_size > 12:
                with pending.open("rb") as f:
                    f.seek(-8, 2)
                    complete = f.read(4) == b"IEND"
                if complete:
                    pending.replace(path)
                    print(name, path.stat().st_size, flush=True)
                    return
        raise RuntimeError("Capture failed " + name)

    for label, k in nodes.items():
        with Usd.EditContext(stage, edits), Sdf.ChangeBlock():
            for name, m in zip(names, inv @ matrices(links[k]), strict=True):
                p = robot.GetChild(name)
                if p:
                    p.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(m.T.tolist()))
            for name, m in zip(BODIES, matrices(poses[k]), strict=True):
                p = stage.GetPrimAtPath("/World/Objects/" + name)
                p.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(m.T.tolist()))
        if label == "Final":
            shot("Final", (-1.45, 2.55, 2.02), (0, 0.38, 0.715), 18.8)
        elif label in ("Grip", "Upstroke", "Impact"):
            shot(label + "_Overview", (1.20, 2.66, 2.14), (0, 0.44, 0.72), 18.8)
            shot(label + "_Profile", (2.10, 0.68, 1.5), (0, 0.42, 1.04), 27)
            shot(label + "_Overhead", (0, 0.96, 2.58), (0, 0.51, 1.025), 24)
        if label in ("Grip", "Upstroke", "Impact", "Final"):
            for i, side in enumerate(("Left", "Right")):
                axis = Rotation.from_quat(poses[k, i, 3:]).as_matrix()[:, 2]
                grip = poses[k, i, :3] - (LEVER - TIP) * axis
                inside = (1 if i == 0 else -1) * np.cross(axis, [0, 0, 1])
                at = grip + axis * 0.038 + [0, 0, 0.01]
                shot(
                    label + "_Grip" + side,
                    grip - 0.315 * inside + 0.065 * axis + [0, 0, 0.116],
                    at,
                    24,
                )
                shot(
                    label + "_Thumb" + side,
                    grip + 0.34 * inside + 0.04 * axis + [0, 0, -0.04],
                    at,
                    24,
                )
                shot(
                    label + "_Wrap" + side,
                    grip - 0.245 * axis - 0.075 * inside - [0, 0, 0.07],
                    grip,
                    26,
                )
        if label == "Final":
            continue
        right = label in ("Tom", "Ride")
        p = poses[k, int(right)]
        tip = p[:3] + Rotation.from_quat(p[3:]).apply([0, 0, TIP])
        shot(
            label + "_Impact", tip + [-0.25 if right else 0.25, -0.095, 0.132], tip, 32
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("build/review_drumkit"))
    parser.add_argument("--drop", action="store_true")
    parser.add_argument("--stills", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "hide_ui": False,
            "multi_gpu": False,
            "active_gpu": args.gpu,
            "physics_gpu": args.gpu,
            "width": 1280,
            "height": 800,
            "extra_args": [
                "--/app/viewport/grid/enabled=false",
                "--/plugins/carb.tasking.plugin/threadCount=8",
                "--/plugins/omni.tbb.globalcontrol/maxThreadCount=8",
                "--/app/runLoops/main/rateLimitEnabled=false",
            ],
        }
    )
    try:
        if args.drop:
            drop(args.out)
        elif args.stills:
            stills(app, args.out)
        else:
            perform(args.out, args.gpu)
    finally:
        app.close()


if __name__ == "__main__":
    main()
