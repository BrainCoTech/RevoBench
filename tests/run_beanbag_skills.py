"""Exercise the five installed beanbag controls in headless Isaac Sim."""

import argparse
from pathlib import Path

import numpy as np


def check(panel, condition, start):
    from revobench.beanbag_sim import HANDS
    from revobench.skills import CONTINUOUS_TOSSES

    panel.select("beanbag_toss")
    panel.beanbag(start)
    assert panel.running, panel.status.text
    session = panel.session
    model = session.policy
    memory = model.memory
    assert model.actor_condition == condition
    catches = 0
    try:
        while True:
            key = session.skill
            prev = panel.beanbag_catches
            panel.beanbag_tick()
            assert panel.session is session and session.policy is model
            assert model.memory is memory
            assert session.image.shape == (192, 256, 3)
            assert session.loads.shape == (2, 6)
            assert np.isfinite(session.loads).all() and (session.loads >= 0).all()
            assert session.action.shape == (56,) and np.isfinite(session.action).all()
            assert not session.trace[:, 8].any() and not session.sim.surface[:, 2].any()
            if key != "pickup":
                assert not session.trace[:, 7].any()
            if panel.running and prev == panel.beanbag_catches:
                continue
            if key == "pickup":
                assert session.side == start.removeprefix("pickup_")
                assert session.trace[-1, 2] > 0.99
            else:
                assert key.endswith("_to_" + session.side)
                catches += 1
            assert session.trace[-1, 3 + HANDS.index(session.side)] > 0.05
            print(start, key, session.tick, session.side, flush=True)
            if panel.running:
                continue
            assert session.complete and panel.buttons["continuous"].enabled
            if catches == CONTINUOUS_TOSSES:
                break
            assert prev is None
            held = session.side
            action = "left_to_right" if held == "left" else "right_to_left"
            before = session.sim.data.qpos.copy()
            time = session.sim.data.time
            last = memory.last.copy()
            panel.beanbag("continuous" if not catches else action)
            assert panel.running and session.skill == action
            assert session.sim.data.time == time
            np.testing.assert_array_equal(session.sim.data.qpos, before)
            np.testing.assert_array_equal(memory.last, last)
    finally:
        panel.close()


def run(app, condition):
    import omni.usd
    from omni import ui
    from pxr import Sdf

    import revobench
    from revobench.skills import Skills
    from revobench.tactile import Touch

    stage = omni.usd.get_context().get_stage()
    edits = Sdf.Layer.CreateAnonymous("motion")
    scene = Path(revobench.__file__).with_name("scenes") / "beanbag_toss.usda"
    stage.GetSessionLayer().subLayerPaths = [edits.identifier, str(scene)]
    for _ in range(4):
        app.update()
    window = ui.Window("Beanbag skills", width=540, height=920)
    with window.frame, ui.VStack():
        panel = Skills(stage, edits, Touch(stage), lambda: None)
    for start in ("left_to_right", "right_to_left", "pickup_left", "pickup_right", "continuous"):
        check(panel, condition, start)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-condition", required=True, choices=["G0V0T1"])
    args = parser.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        run(app, args.actor_condition)
        print("All five beanbag controls passed", flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    else:
        app.close()
