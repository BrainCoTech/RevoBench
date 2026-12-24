"""Exercise the private PhysX stage and tactile transitions in headless Kit."""

import traceback
from pathlib import Path
from unittest.mock import patch

import revobench


def check_writeback(sim):
    import carb
    from omni.physx.bindings._physx import SETTING_UPDATE_TO_USD

    settings = carb.settings.get_settings()
    original = settings.get(SETTING_UPDATE_TO_USD)

    def interrupt():
        assert settings.get(SETTING_UPDATE_TO_USD) is False
        raise InterruptedError

    try:
        for enabled in (True, False):
            settings.set(SETTING_UPDATE_TO_USD, enabled)
            sim.step(sim.target, "Hold")
            assert settings.get(SETTING_UPDATE_TO_USD) is enabled
            with patch.object(sim, "before_step", interrupt):
                try:
                    sim.step(sim.target, "Interrupt")
                except InterruptedError:
                    pass
                else:
                    raise AssertionError("The substep callback did not run")
            assert settings.get(SETTING_UPDATE_TO_USD) is enabled
    finally:
        settings.set(SETTING_UPDATE_TO_USD, original)
    print("PASS PhysX writeback restored after normal and interrupted steps")


def check_curves(stage, edits):
    import numpy as np

    from revobench.joints import begin_stroke, joint_angles, joint_model
    from revobench.motion import begin_drag

    initial = {s: joint_angles(stage, s) for s in ("left", "right")}
    for side, other in (("left", "right"), ("right", "left")):
        low, high = joint_model(side).bounds.T
        goal = initial[side].copy()
        # Curl three index joints, then adjust only the tip past its limit.
        draw = begin_stroke(stage, edits, side, hand=True)
        assert draw([6, 7, 8], [0.4, 0.5, 0.3])
        goal[13:16] = low[13:16] + (high - low)[13:16] * [0.4, 0.5, 0.3]
        np.testing.assert_allclose(joint_angles(stage, side), goal, atol=1e-4)
        assert draw([8], [1.1])
        goal[15] = high[15]

        # Wrist changes must transport the hand rigidly, preserving its curls.
        arm = begin_stroke(stage, edits, side, hand=False)
        goal[[0, 6]] += [2, -3]
        assert arm([0, 6], ((goal - low) / (high - low))[[0, 6]])
        np.testing.assert_allclose(joint_angles(stage, side), goal, atol=1e-4)
        np.testing.assert_array_equal(joint_angles(stage, other), initial[other])
        with patch("revobench.self_collision.SelfCollision.sweep", return_value=None):
            assert not arm([3], [0.5])
        np.testing.assert_allclose(joint_angles(stage, side), goal, atol=1e-4)

        # A relative jog after drawing starts at the accepted pose.
        assert begin_drag(stage, edits, side, "Index")(-2)
        goal[13:16] -= 2
        np.testing.assert_allclose(joint_angles(stage, side), goal, atol=1e-4)
        edits.Clear()
        np.testing.assert_array_equal(joint_angles(stage, side), initial[side])
    print("PASS joint strokes, limits, blocked edits, relative jogs and reset")


def run():
    import numpy as np
    import omni.usd
    from pxr import Gf, Sdf, Usd

    from revobench.contact import Contact, Surface
    from revobench.desktop import Desktop
    from revobench.joints import joint_angles
    from revobench.physics import Manipulation

    folder = Path(revobench.__file__).with_name("scenes")
    stage = omni.usd.get_context().get_stage()
    edits = Sdf.Layer.CreateAnonymous("motion")
    name = "install_dimm_power_on"
    stage.GetSessionLayer().subLayerPaths = [edits.identifier, str(folder / f"{name}.usda")]
    check_curves(stage, edits)
    sim = Manipulation(stage, edits, name, Desktop)
    try:
        # Freeze the visible scene during a two-handed grip.
        steps = sim.task.run(sim, 0)
        for _ in range(280):
            next(steps)
        sim.show()
        measured = sim.hand.get_dof_positions()[0, sim.ids]
        for side, angles in zip(("left", "right"), measured, strict=True):
            np.testing.assert_allclose(joint_angles(stage, side), np.degrees(angles), atol=1e-3)
        print("PASS all 56 displayed angles match measured PhysX positions")
        check_writeback(sim)
    finally:
        sim.close()

    sensor = Contact(stage)
    target = stage.GetPrimAtPath("/World/Objects/dimm")
    position = target.GetAttribute("xformOp:translate")
    grip = position.Get()
    far = grip + Gf.Vec3d(0, 0, 1)
    slide = Gf.Vec3d(0.0005, 0, 0)

    def replay():
        sensor.bind(target)
        frames = []
        # Start clear of the fingers so both runs initialize before the grip.
        for point in (far, grip, grip + slide, far, far, grip - slide, grip):
            position.Set(point)
            frames.append(sensor.read())
        return frames

    with Usd.EditContext(stage, edits):
        with patch.object(Surface, "out_of_reach", return_value=False):
            reference = replay()
        actual = replay()
    for side, hand in sensor.hands.items():
        assert hand.env.common_step_counter == 5
        assert actual[1][side][0].any() and actual[5][side][0].any()
        for expected, reading in zip(reference, actual, strict=True):
            for a, b in zip(expected[side], reading[side], strict=True):
                np.testing.assert_array_equal(a, b)
    print("PASS grip, slide, separation and re-contact match full sensor reads")

    edits.Clear()
    stage.GetSessionLayer().subLayerPaths = [edits.identifier, str(folder / "cube_reorient.usda")]
    cube = stage.GetPrimAtPath("/World/Objects/cube_right")
    sensor.bind(cube)
    sensor.read()
    with Usd.EditContext(stage, edits):
        cube.GetAttribute("xformOp:translate").Set(far)
    sensor.read()
    assert all(h.env.common_step_counter == 2 for h in sensor.hands.values())
    print("PASS moving cubelets bypass the rigid bounds check")


if __name__ == "__main__":
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        run()
    except Exception:
        # Kit's fast shutdown can otherwise swallow the traceback and exit with 0.
        traceback.print_exc()
        app.app.post_quit(1)
        app.update()
        raise
    finally:
        app.close()
