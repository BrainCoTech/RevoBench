"""Check simultaneous PhysX pad contact and RevoSim MT in headless Kit."""

from collections import Counter
from pathlib import Path

import revobench


def loaded_pads(sim):
    from pxr import PhysicsSchemaTools

    path = PhysicsSchemaTools.intToSdfPath
    headers, contacts = sim.sim.get_contact_report()
    for h in headers:
        start = h.contact_data_offset
        if not any(any(contacts[i].impulse) for i in range(start, start + h.num_contact_data)):
            continue
        for collider, other in ((h.collider0, h.actor1), (h.collider1, h.actor0)):
            for side in ("left", "right"):
                if f"/{side}_index_DIP_rubber_link/" in str(path(collider)):
                    yield side, path(other).name


def run():
    import numpy as np
    import omni.usd
    from omni import ui
    from pxr import Sdf
    from revosim.resources import FINGERS

    from revobench.physics import Manipulation
    from revobench.tabletop.safety import SHOULDER_M, reporting_links
    from revobench.tactile import Touch
    from revobench.typing_task import Typing

    stage = omni.usd.get_context().get_stage()
    folder = Path(revobench.__file__).with_name("scenes")
    index = FINGERS.index("index")
    scene = "type_text"
    # RhO uses both shifts and crosses several rows on the way to left Shift.
    expected = {"left": ["key_18", "key_34", "key_41"], "right": ["key_52", "key_23"]}
    edits = Sdf.Layer.CreateAnonymous("motion")
    stage.GetSessionLayer().subLayerPaths = [edits.identifier, str(folder / f"{scene}.usda")]
    with ui.VStack():
        touch = Touch(stage)
    sim = Manipulation(stage, edits, scene, Typing)
    counts = Counter()
    try:
        links = reporting_links(sim)
        elbows = [sim.meta.link_names.index(f"Link4_{s}") for s in "LR"]
        assert len(links) == 66
        sim.task.text = "RhO"
        for _ in sim.task.run(sim, 0):
            assert sim.hand.get_link_transforms()[0, elbows, 2].max() <= SHOULDER_M
            loaded = set(loaded_pads(sim))
            if not loaded:
                continue
            sim.show()
            touch.select(sim.task.target)
            sensor = touch.bind()
            readings = sensor.read()
            for side, body in loaded:
                depth, marker, pressure = readings[side]
                pad = sensor.hands[side].pressure
                channels = pad.channel[np.asarray(pad.regions) == "index_tip"]
                if depth[index].any() and marker[index].any() and pressure[channels].any():
                    counts[side, body] += 1
        for side, bodies in expected.items():
            for body in bodies:
                assert counts[side, body] >= 3, (scene, side, body, counts)
        print("PASS", scene, counts, flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        run()
    finally:
        app.close()
