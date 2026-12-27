"""Run all 36 consecutive Turn commands with the installed Isaac Sim and RevoBench."""

import argparse
from itertools import product
from pathlib import Path

import revobench


def run():
    import numpy as np
    from pxr import Usd

    from revobench.dice import ARM, NORMALS, START, Dice
    from revobench.physics import Manipulation, matrices

    name = "double_dice_reorient"
    stage = Usd.Stage.Open(str(Path(revobench.__file__).parent / "scenes" / f"{name}.usda"))
    sim = Manipulation(stage, stage.GetSessionLayer(), name, Dice)
    try:
        palms = [sim.meta.link_names.index(f"{side}_hand_base_link") for side in ("left", "right")]
        elbows = [sim.meta.link_names.index(f"Link4_{side}") for side in "LR"]
        assert sim.task.up() == (1, 1)
        for faces in product(range(1, 7), repeat=2):
            sim.task.faces = faces
            motion = np.zeros(2)
            for label in sim.task.run(sim, 0):
                assert label and np.all(sim.target[:, :7] == ARM), faces
                measured = sim.hand.get_dof_positions()[0, sim.ids]
                assert np.max(np.abs(measured[:, :7] - ARM)) < 0.005, faces
                motion = np.maximum(motion, np.max(np.abs(measured[:, 7:] - START), axis=1))
                links = matrices(sim.hand.get_link_transforms()[0])
                assert np.all(links[palms, 2, 0] > 0.85), faces
                assert np.all(links[elbows, 2, 3] < links[palms, 2, 3]), faces
                if sim.clock % 32 == 0:
                    sim.show()
            sim.show()
            assert sim.task.up() == faces, faces
            assert np.all(motion[np.asarray(faces) != 1] > 0.1), faces
            normals = NORMALS[np.asarray(faces) - 1]
            alignment = sim.task.rotations().apply(normals)[:, 2]
            assert alignment.min() >= 0.985, faces
            print("PASS", faces, "alignment", alignment.round(5), flush=True)
    finally:
        sim.close()


if __name__ == "__main__":
    from isaacsim import SimulationApp

    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0, help="Kit/Vulkan physical GPU index")
    args = parser.parse_args()
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": args.gpu})
    try:
        run()
    finally:
        app.close()
