"""Exercise each installed coin plan, the loss guard and stage cleanup in Isaac Sim."""

import sys
from pathlib import Path

import revobench


def run():
    import numpy as np
    from pxr import Usd, UsdGeom

    from revobench.coin_roll import INDEX, SIDES, CoinRoll

    stage = Usd.Stage.Open(
        str(Path(revobench.__file__).parent / "scenes/coin_roll.usda")
    )
    edits = stage.GetSessionLayer()
    display = stage.GetPrimAtPath("/World/Objects/coin")

    def world():
        return np.asarray(
            UsdGeom.XformCache().GetLocalToWorldTransform(display)
        ).T.copy()

    home = world()
    for bad in (("both", "left"), ("right", "back")):
        try:
            CoinRoll(stage, edits, *bad)
        except ValueError:
            assert edits.empty
        else:
            raise AssertionError("Invalid coin skill accepted")

    def advance(skill, transition):
        def state():
            return [
                a.copy()
                for a in (
                    skill.hand.get_dof_positions(),
                    skill.hand.get_dof_velocities(),
                    skill.hand.get_dof_position_targets(),
                    skill.coin.get_transforms(),
                    skill.coin.get_velocities(),
                    world(),
                )
            ]

        before = state()
        clock, sid = skill.clock, skill.sim.get_attached_stage()
        transition()
        assert sid and skill.sim.get_attached_stage() == sid
        assert clock == skill.clock
        for a, b in zip(before, state(), strict=True):
            np.testing.assert_array_equal(a, b)

    def play(skill):
        source = SIDES[skill.source]
        start = skill.clock
        assert skill.actor_condition == ("G1V0T1" if skill.toss else "G1V1T1")
        low, high = skill.hand.get_dof_limits()[0, skill.ids].transpose(2, 0, 1)
        targets = np.concatenate([skill.start[None], skill.commands])
        assert np.all((low <= targets) & (targets <= high))
        motion = [world()]
        tip = skill.meta.link_names.index(source + "_index_DIP_Link")
        heights = [skill.hand.get_link_transforms()[0, tip, 2]]
        for k in range(len(skill.commands)):
            done = skill.step()
            assert done == (k + 1 == len(skill.commands))
            motion.append(world())
            heights.append(skill.hand.get_link_transforms()[0, tip, 2])
            np.testing.assert_allclose(motion[-1][:3, 3], skill.pose[:3], atol=1e-6)
        assert skill.clock - start == len(skill.commands) * 8
        assert skill.hold >= 120 and skill.complete
        transforms = np.stack(motion)
        np.testing.assert_allclose(np.linalg.det(transforms[:, :3, :3]), 1, atol=1e-5)
        positions = transforms[:, :3, 3]
        dx = positions[-1, 0] - positions[0, 0]
        if skill.toss:
            assert skill.launched and skill.caught and skill.flight >= 96
            assert (dx if source == "left" else -dx) > 0.2
            assert np.max(positions[:, 2]) > 1.18
            assert np.linalg.norm(skill.coin.get_velocities()[0, :3]) < 0.01
        else:
            assert skill.reached == 4 and skill.flips == 3
            assert (dx if skill.direction == "left" else -dx) > 0.07
            normals = transforms[:, 2, 2]
            assert np.count_nonzero(np.diff(np.sign(normals))) == 3
            assert abs(normals[-1]) > 0.98
            assert np.ptp(heights) > 0.015
            assert np.linalg.norm(np.diff(positions, axis=0), axis=1).max() < 0.007
        print(
            "PASS",
            skill.actor_condition,
            "toss" if skill.toss else "roll",
            source,
            f"dx={dx:.4f} m, hold={skill.hold / 480:.3f} s",
            flush=True,
        )

    for source in SIDES:
        for direction in SIDES:
            skill = CoinRoll(stage, edits, source, direction)
            try:
                assert not skill.coin.get_velocities().any()
                try:
                    skill.start_toss()
                except RuntimeError:
                    assert not skill.toss
                else:
                    raise AssertionError("Accepted a toss before the final finger")
                play(skill)
                advance(skill, skill.start_toss)
                play(skill)
                assert skill.can_return == (direction == source)
                if skill.can_return:
                    advance(skill, skill.start_return)
                    assert SIDES[skill.source] != source
                    play(skill)
                    advance(skill, skill.start_toss)
                    play(skill)
                assert not skill.can_return
                try:
                    skill.start_return()
                except RuntimeError:
                    assert skill.complete
                else:
                    raise AssertionError("Accepted an unsupported return")
                ending = world()
            finally:
                skill.close()
            np.testing.assert_array_equal(world(), ending)
            edits.Clear()
            np.testing.assert_array_equal(world(), home)

    skill = CoinRoll(stage, edits, "left", "right")
    try:
        # Only the test changes this initial state, before the first command.
        free = skill.initial[None].copy()
        free[0, 0] -= 0.15
        skill.coin.set_transforms(free, INDEX)
        try:
            for _ in range(4):
                skill.step()
        except RuntimeError as error:
            assert str(error) == "Coin lost"
            assert skill.pose[2] < free[0, 2] - 0.01 and skill.reached == 0
        else:
            raise AssertionError("Unsupported coin was accepted")
    finally:
        skill.close()
    assert "mujoco" not in sys.modules
    print("PASS gravity and contact loss", flush=True)


if __name__ == "__main__":
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        run()
    finally:
        app.close()
