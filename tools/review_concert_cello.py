"""Record a native 480 Hz trace and frame-synchronous RevoSim MT evidence.

Run with the Isaac Sim Python environment from the repository root.
Use revobench.tabletop.verify_concert_cello for offline analysis and audio.
"""

import argparse
from pathlib import Path

import numpy as np


def phase_zero(out):
    """With no robot present, the initially touching bow must fall away freely."""
    import json

    import omni.physx
    from omni.physics import tensors
    from pxr import PhysicsSchemaTools, Usd, UsdGeom, UsdUtils
    from scipy.spatial.transform import Rotation

    from revobench.physics import STEP
    from revobench.tabletop.concert_cello import BODIES
    from revobench.tabletop.concert_cello_motion import ANCHOR, FRAME, PIN
    from revobench.tabletop.safety import require
    from revobench.tabletop.verify_concert_cello import audit_stage

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    stage.GetRootLayer().subLayerPaths = [
        str(Path("src/revobench/models", name + "_physics.usdc").resolve())
        for name in ("tabletop_revotron", "concert_cello")
    ]
    stage.GetPrimAtPath("/revotron_bimanual").SetActive(False)
    audit_stage(stage)
    sim = omni.physx.get_physx_simulation_interface()
    require(not sim.get_attached_stage(), "Stop the timeline first")
    sid = UsdUtils.StageCache.Get().Insert(stage)
    states = []
    contacts = []
    try:
        sim.attach_stage(sid.ToLongInt())
        for k in range(240):
            sim.simulate(STEP, k * STEP)
            sim.fetch_results()
            if not k:
                view = tensors.create_simulation_view("numpy", sid.ToLongInt())
                bodies = [view.create_rigid_body_view("/Objects/" + n) for n in BODIES]
            states.append([b.get_transforms()[0].copy() for b in bodies])
            heads, data = sim.get_contact_report()
            for h in heads:
                if not h.num_contact_data:
                    continue
                names = [
                    str(PhysicsSchemaTools.intToSdfPath(a)) for a in (h.collider0, h.collider1)
                ]
                for j in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                    c = data[j]
                    force = abs(np.dot(c.normal, c.impulse)) / STEP
                    if force > 1e-5:
                        contacts.append([k, *names, float(force), float(-1000 * c.separation)])
    finally:
        sim.detach_stage()
        UsdUtils.StageCache.Get().Erase(sid)
    poses = np.array(states)
    p = poses[:, 0, :3] * 1000
    r = Rotation.from_quat(poses[:, 0, 3:]).as_matrix()
    bow = poses[:, 1, :3] * 1000
    ang = np.rad2deg(Rotation.from_matrix(r @ FRAME.T).magnitude())
    slip = np.linalg.norm(p + r @ PIN - ANCHOR, axis=1)
    hair = [
        x
        for x in contacts
        if any(a.endswith("/hair") for a in x[1:3]) and any("/string_" in a for a in x[1:3])
    ]
    require(hair and bow[0, 2] - bow[-1, 2] > 800, "Bow is not falling freely from the strings")
    require(0 < ang.max() < 1 and np.ptp(ang[-30:]) < 0.001 and slip.max() < 0.5, "Unstable socket")
    stats = {
        "steps": len(p),
        "dt": STEP,
        "tilt_deg_peak": float(ang.max()),
        "settled_variation_deg": float(np.ptp(ang[-30:])),
        "pin_drift_mm": float(slip.max()),
        "bow_drop_mm": float(bow[0, 2] - bow[-1, 2]),
        "hair_hits": len(hair),
        "hair_force_N": max(x[3] for x in hair),
        "hair_depth_mm": max(x[4] for x in hair),
    }
    print("Phase 0", stats)
    (out / "phase0.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
    np.savez_compressed(out / "phase0.npz", poses=poses, contacts=json.dumps(contacts))


def capture(out):
    from pxr import Usd

    from revobench.contact import Contact
    from revobench.physics import Manipulation
    from revobench.tabletop.concert_cello import DIGITS, ConcertCello

    stage = Usd.Stage.Open(str(Path("src/revobench/scenes/concert_cello.usda").resolve()))
    sim = Manipulation(stage, stage.GetSessionLayer(), "concert_cello", ConcertCello)
    try:
        task = sim.task
        sensor = Contact(stage)
        sensor.bind(tuple(task.objects))
        sides = ("left", "right")
        masks = {}
        for side in sides:
            pad = sensor.hands[side].pressure
            masks[side] = [
                np.unique(pad.channel[np.array(pad.regions) == f + "_tip"]) for f in DIGITS
            ]
        mt = np.empty((len(task.plan), 2, 5, 3), np.float32)
        pressure = np.empty((len(task.plan), 2, 451), np.float32)
        clocks = []
        for i in range(len(task.plan)):
            task.step()
            sim.show()
            readings = sensor.read()
            clocks.append(sim.clock)
            for j, side in enumerate(sides):
                depth, marker, channels = readings[side]
                mt[i, j, :, 0] = depth.max((1, 2)) * 1000
                mt[i, j, :, 1] = abs(marker).max((1, 2)) * 1000
                mt[i, j, :, 2] = [channels[mask].max() for mask in masks[side]]
                pressure[i, j] = channels
            if i % 64 == 0:
                print("MT", i, sim.clock, mt[i].max(1).round(3).tolist(), flush=True)
        np.savez_compressed(
            out / "trace.npz", **task.trace(), mt=mt, pressure=pressure, mt_steps=clocks
        )
        print("Captured", sim.clock, "steps and", len(task.contacts), "contacts", flush=True)
    finally:
        sim.close()


def stills(app, out):
    """Draw captured poses on the viewer stage after detaching PhysX."""
    import omni.replicator.core as rep
    import omni.usd
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom

    from revobench import ROBOT
    from revobench.physics import matrices
    from revobench.tabletop.concert_cello import BODIES

    scene = Path("src/revobench/scenes/concert_cello.usda").resolve()
    stage = omni.usd.get_context().get_stage()
    edits = Sdf.Layer.CreateAnonymous("cello_review")
    stage.GetSessionLayer().subLayerPaths = [edits.identifier, str(scene)]
    root = stage.GetPrimAtPath(ROBOT)
    inv = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(root).GetInverse()).T
    with np.load(out / "trace.npz", allow_pickle=False) as trace:
        names = trace["names"].tolist()
        links = trace["links"]
        poses = trace["poses"]
    checkpoints = (("Ready", 21), ("DownBow", 427), ("UpBow", 450), ("Final", len(poses) // 8))
    for label, tick in checkpoints:
        step = tick * 8 - 1
        with Usd.EditContext(stage, edits), Sdf.ChangeBlock():
            for i, m in enumerate(inv @ matrices(links[step])):
                prim = root.GetChild(names[i])
                if prim:
                    prim.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(m.T.tolist()))
            for name, m in zip(BODIES, matrices(poses[step]), strict=True):
                prim = stage.GetPrimAtPath("/World/Objects/" + name)
                prim.GetAttribute("xformOp:transform").Set(Gf.Matrix4d(m.T.tolist()))
        views = (
            ["Overview"]
            if label == "Final"
            else ["Overview", "Profile", "LeftFingering", "RightBowGrip", "BowString", "Thumb"]
        )
        for name in views:
            camera = "/World/" + ("RightBowGrip" if name == "Thumb" else name)
            if name in ("RightBowGrip", "Thumb"):
                centre = poses[step, 1, :3].astype(float) + [0, 0, 0.01]
                eye = centre + (
                    [-0.08, 0.34, -0.095] if name == "RightBowGrip" else [0.11, -0.19, -0.215]
                )
                look = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*centre), Gf.Vec3d(0, 0, 1))
                with Usd.EditContext(stage, edits):
                    stage.GetPrimAtPath(camera).GetAttribute("xformOp:transform").Set(
                        look.GetInverse()
                    )
            product = rep.create.render_product(camera, (1440, 900))
            reader = rep.AnnotatorRegistry.get_annotator("rgb")
            reader.attach([product])
            try:
                for _ in range(15):
                    app.update()
                rep.orchestrator.step(rt_subframes=8, pause_timeline=True, delta_time=0.0)
                for _ in range(5):
                    app.update()
                frame = np.asarray(reader.get_data())[:, :, :3]
                filename = "Final.png" if label == "Final" else f"{label}_{name}.png"
                Image.fromarray(frame).save(out / filename)
                print("Rendered", step, filename, flush=True)
            finally:
                reader.detach()
                product.destroy()


def main(app):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("build/review_concert_cello"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--phase0", action="store_true", help="Test the unloaded socket and unheld bow"
    )
    modes.add_argument("--stills", action="store_true", help="Render an existing capture")
    options = parser.parse_args()
    options.out.mkdir(exist_ok=True, parents=True)
    if options.stills:
        stills(app, options.out)
    elif options.phase0:
        phase_zero(options.out)
    else:
        capture(options.out)


if __name__ == "__main__":
    from isaacsim import SimulationApp

    simulator = SimulationApp(
        {
            "headless": True,
            "multi_gpu": False,
            "active_gpu": 0,
            "physics_gpu": 0,
            "disable_viewport_updates": True,
        }
    )
    try:
        main(simulator)
    finally:
        simulator.close()
