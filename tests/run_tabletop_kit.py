"""Exercise actual Kit widgets, stage writeback and RevoSim MT on a GPU."""

import argparse
import json
import logging
import traceback
from functools import lru_cache
from pathlib import Path

import revobench


@lru_cache(maxsize=128)
def capsule_points(radius, height):
    import trimesh

    return trimesh.creation.capsule(radius=radius, height=height).vertices


def displayed_points(bodies, cache):
    """Rebuild world-space reference vertices from the current USD transforms."""
    import numpy as np
    from pxr import Usd, UsdGeom

    verts = []
    for body in bodies:
        for p in Usd.PrimRange(body):
            if p.IsA(UsdGeom.Mesh) and p.GetAttribute("faceVertexCounts").Get():
                points = np.asarray(p.GetAttribute("points").Get())
            elif p.IsA(UsdGeom.Capsule):
                # Each harp string consists of two independently moving Z-axis spans.
                capsule = UsdGeom.Capsule(p)
                assert capsule.GetAxisAttr().Get() == "Z", p.GetPath()
                points = capsule_points(capsule.GetRadiusAttr().Get(), capsule.GetHeightAttr().Get())
            else:
                continue
            m = np.asarray(cache.GetLocalToWorldTransform(p))
            verts.append(points @ m[:3, :3] + m[3, :3])
    return np.concatenate(verts)


def check_surfaces(sensor):
    """Independently compare the combined MT target to the displayed meshes."""
    import numpy as np
    import warp as wp
    from pxr import UsdGeom

    cache = UsdGeom.XformCache()
    worst = 0.0
    for surface in set(sensor.surfaces.values()):
        if len(surface.bodies) < 2:
            continue
        ref = displayed_points(surface.bodies, cache)
        frame = np.asarray(cache.GetLocalToWorldTransform(surface.target).RemoveScaleShear())
        mesh = wp.to_torch(surface.mesh.points).cpu().numpy()
        world = mesh @ frame[:3, :3] + frame[3, :3]
        assert ref.shape == world.shape, (ref.shape, world.shape)
        error_mm = np.linalg.norm(ref - world, axis=1).max() * 1000.0
        assert error_mm < 1.0e-3, error_mm
        worst = max(worst, float(error_mm))
        # Both the Warp vertices and the HydroShear samples must follow both links.
        assert len(surface.samples) >= 2, "Missing moving HydroShear samples"
        for points, owner, _ in surface.samples:
            assert len(points) == len(owner)
            assert set(owner.unique().tolist()) == set(range(len(surface.bodies)))
    return worst


def run(app, names):
    import numpy as np
    import omni.usd
    from omni import ui
    from pxr import Sdf

    from revobench.skills import Skills
    from revobench.tabletop import TASKS
    from revobench.tactile import Touch

    folder = Path(revobench.__file__).with_name("scenes")
    stage = omni.usd.get_context().get_stage()
    edits = Sdf.Layer.CreateAnonymous("motion")
    window = ui.Window("Tabletop checks", width=420, height=750)
    touch = None
    failed = []
    for name in names or TASKS:
        try:
            edits.Clear()
            stage.GetSessionLayer().subLayerPaths = [
                edits.identifier,
                str(folder / f"{name}.usda"),
            ]
            if touch is None:
                with window.frame, ui.VStack():
                    touch = Touch(stage)
                    skills = Skills(stage, edits, touch, lambda: None)
            else:
                touch.reset()
            skills.select(name)
            app.update()
            skills.start(0)
            session = skills.session
            assert session, skills.status.text
            peaks = np.zeros((2, 3))
            targets = set()
            worst_error = 0.0
            check_count = 0
            while skills.running:
                skills.advance()
                session.show()
                if len(session.task.frames) % 6:
                    continue
                targets.add(skills.last_target)
                sensor = touch.bind()
                readings = sensor.read()
                worst_error = max(worst_error, check_surfaces(sensor))
                check_count += 1
                for i, side in enumerate(("left", "right")):
                    for j, (a, shape) in enumerate(
                        zip(
                            readings[side],
                            ((5, 240, 320), (5, 100, 3), (451,)),
                            strict=True,
                        )
                    ):
                        assert a.shape == shape and np.isfinite(a).all()
                        peaks[i, j] = max(peaks[i, j], np.abs(a).max())
            assert session.task.result and skills.index == 1
            touch.update()
            print("MEASURED", name, peaks.tolist(), flush=True)
            assert np.all(peaks.max(axis=0) > 0), peaks
            active = session.task.peak.max(axis=1) > 0.005
            assert np.all(peaks[active].max(axis=1) > 0), (active, peaks)
            assert targets == {TASKS[name].target}
            print(
                "PASS",
                name,
                json.dumps(
                    {
                        "targets": sorted(targets),
                        "mt": peaks.tolist(),
                        "masses_kg": session.task.masses_kg,
                        "surface_checks": check_count,
                        "surface_error_mm": worst_error,
                        "result": session.task.result,
                    },
                    default=float,
                ),
                flush=True,
            )
            skills.close()
            edits.Clear()
            app.update()
        except Exception:
            logging.getLogger(__name__).exception("Skill failed for %s", name)
            failed.append(name)
            if touch is None:
                break
    if failed:
        raise RuntimeError(f"Failures: {failed}")
    print("ALL PASSED", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", nargs="*")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {"headless": True, "multi_gpu": False, "active_gpu": args.gpu, "physics_gpu": 0}
    )
    try:
        run(app, args.scenes)
    except Exception:
        traceback.print_exc()
        app.app.post_quit(1)
        app.update()
        raise
    finally:
        app.close()
