"""Run the contact skills end to end with the installed Isaac Sim and RevoBench package."""

from pathlib import Path

import revobench

SCENES = (
    "bakery_tongs",
    "bun_weighing",
    "cup_hang",
    "desk_books",
    "desk_cup",
    "desk_drawer",
    "desk_glasses",
    "desk_organization",
    "desk_pens",
    "fasten_screw",
    "fold_glasses",
    "folder_store_pen",
    "fridge_drinks",
    "fruit_basket",
    "hammer",
    "insert_peg",
    "insert_pipette",
    "lift_bucket",
    "make_burger",
    "marker_capping",
    "open_book",
    "open_fridge",
    "power_drill",
    "precision_weighing",
    "pull_jenga_block",
    "real2sim_desk_tidy",
    "solve_burr_puzzle",
    "sop_lab_pipetting",
    "swap_dslr_lens",
    "wooden_labyrinth",
)


def run():
    import numpy as np
    from pxr import Usd

    from revobench.physics import Manipulation
    from revobench.skills import CONTROLLERS

    folder = Path(revobench.__file__).with_name("scenes")
    for scene in SCENES:
        stage = Usd.Stage.Open(str(folder / f"{scene}.usda"))
        edits = stage.GetSessionLayer()
        sim = Manipulation(stage, edits, scene, CONTROLLERS[scene])
        try:
            low, high = sim.bounds.transpose(2, 0, 1)
            for i, action in enumerate(sim.task.actions):
                # Exhaust each action so that the release and stability checks run.
                start = sim.clock
                if scene == "make_burger":
                    previous = sim.target[:, :7].copy()
                    overlap = 0
                for label in sim.task.run(sim, i):
                    valid = (low <= sim.target) & (sim.target <= high)
                    assert label and np.all(valid), (scene, action, label)
                    if scene == "make_burger":
                        # Count simultaneous arm motion, excluding finger closure.
                        arms = sim.target[:, :7]
                        overlap += np.all(np.linalg.norm(arms - previous, axis=1) > 0.001)
                        previous = arms.copy()
                    if sim.clock % 32 == 0:
                        sim.show()
                if scene == "make_burger":
                    assert overlap >= 10, (scene, action, overlap)
                sim.show()
                assert sim.clock > start and edits.GetPrimAtPath("/World/Objects"), scene
                print(f"PASS {scene} / {action}", flush=True)
        finally:
            sim.close()


if __name__ == "__main__":
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True, "multi_gpu": False})
    try:
        run()
    finally:
        app.close()
