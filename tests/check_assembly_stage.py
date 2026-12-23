"""Check passive settling with Isaac Sim 5.1 on Linux, without an Actor or renderer.

Run from the open checkout with the bundled Kit allocator to avoid a USD
Python thread-state hang during CPU-only PhysX initialization.

    export ISAAC_PATH=$(python -c 'import isaacsim, os; print(os.environ["ISAAC_PATH"])')
    LD_PRELOAD="$ISAAC_PATH/kit/libjemalloc.so" PYTHONPATH=src python tests/check_assembly_stage.py
"""

import json
import os
from pathlib import Path


def check():
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

    from revobench import assembly_bench
    from revobench.physics import STEP, Manipulation

    scene = Path(assembly_bench.__file__).parent / "scenes/assembly_bench.usda"
    stage = Usd.Stage.Open(str(scene))
    print("Attaching the PhysX assembly stage", flush=True)
    sim = Manipulation(
        stage, stage.GetSessionLayer(), "assembly_bench", assembly_bench.AssemblyBench
    )
    try:
        task = sim.task
        assert sim.hand.get_dof_positions().shape == (1, 56)
        assert sim.ids.shape == (2, 28) and sorted(sim.ids.ravel()) == list(range(56))
        assert all(task.parts)
        # Contact with the fixed board uses the same pair filtering and force
        # units as the fingertip queries, without commanding the robot.
        support = sim.view.create_rigid_contact_view(
            ["/nut"], [["/fixture"]], max_contact_data_count=256
        )
        initial = task.poses()
        load = []
        assert initial.shape == (5, 7)
        print("Checking one second of passive settling", flush=True)
        for frame in range(1, 480):
            sim.sim.simulate(STEP, frame * STEP)
            sim.sim.fetch_results()
            if 30 <= frame < 120:
                forces, _, _, _, counts, starts = support.get_contact_data(STEP)
                i, n = int(starts[0, 0]), int(counts[0, 0])
                load.append(np.abs(forces[i : i + n]).sum())
        # A free 72 g nut should transmit its weight to the board.
        support_force = float(np.mean(load))
        assert abs(support_force - 0.072 * 9.81) < 0.1, support_force
        final = task.poses()
        sim.show()
        cache = UsdGeom.XformCache()
        shown = np.array(
            [cache.GetLocalToWorldTransform(part).ExtractTranslation() for part in task.parts]
        )
        np.testing.assert_allclose(shown, final[:, :3], atol=1e-6)
        assert stage.GetPrimAtPath("/World/Table/Model").GetChildren()
        physics = UsdUtils.StageCache.Get().Find(sim.sid)
        table = physics.GetPrimAtPath("/Table")
        assert table and any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(table))
        assert sim.links
        assert all(view.get_contact_data(STEP)[4].shape == (1, 3) for view in task.contact)
        for pads in task.pads:
            assert all(link in sim.meta.link_names for link in pads)
        drift = np.linalg.norm(initial[:, :3] - final[:, :3], axis=-1) * 1000
        assert np.all(drift < 1), drift
        assert not task.completed and not task.results
        report = {
            "actor": False,
            "backend": "omni.physx",
            "steps": 480,
            "physics_hz": 480,
            "dofs": sim.ids.size,
            "objects": assembly_bench.OBJECTS,
            "nut_support_mean_N": support_force,
            "contact_views": {name: [1, 3] for name in task.targets},
            "display_translation_error_mm": float(
                np.linalg.norm(shown - final[:, :3], axis=1).max() * 1000
            ),
            "display_links": len(sim.links),
            "drift_mm": drift.tolist(),
        }
        print("PASSIVE", json.dumps(report), flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from isaacsim import AppFramework

    os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
    args = [
        "--no-window",
        "--portable",
        "--/app/fastShutdown=true",
        "--/plugins/carb.tasking.plugin/threadCount=1",
        "--/plugins/omni.tbb.globalcontrol/maxThreadCount=1",
        "--/app/settings/persistent=false",
        "--/persistent/physics/numThreads=0",
    ]
    for folder in ("exts", "extscache", "kit/exts", "kit/extscore", "kit/kernel/exts"):
        args.extend(["--ext-folder", str(Path(os.environ["ISAAC_PATH"]) / folder)])
    app = AppFramework("kit", args + ["--enable", "omni.physx.tensors"])
    try:
        app.update()
        check()
    finally:
        app.close()
