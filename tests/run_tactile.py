"""Compare tactile readings and warm read times across two checkouts on the same machine."""

from hashlib import sha256
from pathlib import Path
from time import perf_counter

import revobench


def run():
    import numpy as np
    import omni.usd
    from pxr import Sdf

    from revobench.contact import Contact
    from revobench.physics import Manipulation
    from revobench.skills import CONTROLLERS

    # RevoSim samples the target from Kit's current stage.
    stage = omni.usd.get_context().get_stage()
    folder = Path(revobench.__file__).with_name("scenes")
    edits = Sdf.Layer.CreateAnonymous("motion")
    sensor = None
    for name in ("install_dimm_power_on", "double_dice_reorient", "hammer"):
        edits.Clear()
        stage.GetSessionLayer().subLayerPaths = [edits.identifier, str(folder / f"{name}.usda")]
        if sensor is None:
            sensor = Contact(stage)
        sim = Manipulation(stage, edits, name, CONTROLLERS[name])
        try:
            objects = stage.GetPrimAtPath("/World/Objects")
            for i, action in enumerate(sim.task.actions):
                if name == "double_dice_reorient":
                    target = tuple(objects.GetChild(d) for d in ("die_a", "die_b"))
                elif name == "install_dimm_power_on" and i == 1:
                    target = objects.GetPrimAtPath("power_unit/Model/power_cap")
                else:
                    key = sim.task.targets[i] if hasattr(sim.task, "targets") else sim.task.target
                    target = objects.GetChild(key)
                sensor.bind(target)
                digest = sha256()
                times = []
                peaks = np.zeros(3)
                for tick, _ in enumerate(sim.task.run(sim, i), 1):
                    if tick % 4:
                        continue
                    sim.show()
                    start = perf_counter()
                    readings = sensor.read()
                    times.append(1000 * (perf_counter() - start))
                    for side in ("left", "right"):
                        depth, markers, pressure = readings[side]
                        assert depth.shape == (5, 240, 320)
                        assert markers.shape == (5, 100, 3)
                        assert pressure.shape == (451,)
                        for j, values in enumerate(readings[side]):
                            assert np.isfinite(values).all()
                            digest.update(values.tobytes())
                            peaks[j] = max(peaks[j], np.abs(values).max())
                assert np.all(peaks > 0), (name, action, peaks)
                median, p95 = np.percentile(times[5:], [50, 95])
                print(
                    f"{name} / {action}: {len(times)} reads, warm median {median:.2f} ms, "
                    f"p95 {p95:.2f} ms, peaks {peaks}, SHA256 {digest.hexdigest()}",
                    flush=True,
                )
        finally:
            sim.close()


if __name__ == "__main__":
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        run()
    finally:
        app.close()
