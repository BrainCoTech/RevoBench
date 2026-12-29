# RevoBench

**English** | [简体中文](README.zh-CN.md)

[![RevoBench Tasks & Skills](https://img.shields.io/badge/RevoBench-76%20Tasks%20%26%20Skills-0A66C2?style=for-the-badge)](docs/TASKS.md)
[![Website](https://img.shields.io/badge/Project-Website-2EA44F?style=for-the-badge)](https://braincotech.github.io/revobench-web/)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1.0-76B900?style=for-the-badge)](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/)
[![License](https://img.shields.io/badge/License-Apache%202.0-555555?style=for-the-badge)](LICENSE)

[**76 built-in scenes · native viewer recordings (1× with adaptive PiP)**](docs/TASK_VIDEOS.md)<br>
[6 new tasks and videos](https://github.com/BrainCoTech/RevoBench/releases/tag/viewer-skills-20261229-76) · [All 76 recordings](docs/TASK_VIDEOS.md#viewer-skills) · [Blender archive (24 listed clips at 1.5×)](docs/TASK_VIDEOS.md#blender-25)

[Tasks & Skills Catalog](docs/TASKS.md) · [Task Taxonomy & DTCH Rubric](docs/TASK_TAXONOMY.md) · [Contributing](CONTRIBUTING.md) · [Project website](https://braincotech.github.io/revobench-web/) · [Demos](https://braincotech.github.io/revobench-web/#scenes) · [Release roadmap](#release-roadmap)

**RevoBench is a benchmark for tactile dexterity and bimanual manipulation in embodied AI.** During a delicate grasp, a robot’s fingers often block the camera’s view of the contact points. RevoBench explores how robots can combine vision and touch to coordinate both hands and adjust their grip as they move.

This repository contains an interactive viewer built on Isaac Sim. Run `revobench visualize` on Ubuntu to control RevoTron’s arms and fingers with your mouse or run a built-in skill. Watch the motion from the head and wrist cameras, then switch to the tactile panel to see where the fingertips make contact and how pressure shifts across the fingers and palms.

Browse the full [**Tasks & Skills Catalog**](docs/TASKS.md) for screenshots, skill controls, and usage notes for all 76 bundled scenes, or visit the [project website](https://braincotech.github.io/revobench-web/#tasks) for the latest demos.

[![RevoTron holding a cube in its right hand, with fingertip and palm readings on the right and motion controls below](docs/images/cube-reorient.png)](docs/images/cube-reorient.png)

The top of the **Tactile** panel shows marker displacement and contact depth at each fingertip. The two maps below show the responses of the piezoresistive sensors on each hand.

| Camera views | Fingertip contact | Interactive skills |
| :---: | :---: | :---: |
| [![Head and wrist camera views as the robot lifts a carton](docs/images/lift-carton.png)](docs/images/lift-carton.png) | [![Thumb and index finger contact depth as the robot aligns a memory module](docs/images/install-dimm-power-on.png)](docs/images/install-dimm-power-on.png) | [![The robot typing RevoBench! on a keyboard with the text appearing on the monitor](docs/images/type-text.png)](docs/images/type-text.png) |
| See all three camera feeds at once. | Compare contact depth across fingers. | Change skill inputs and watch the robot respond. |

## Quick start

New to Isaac Sim? Start with [Ubuntu setup](#ubuntu-setup). If you already have Isaac Sim 5.1 and Isaac Lab 2.3.2, activate your Python 3.11 environment and run these commands from the repository root.

```bash
python -m pip install -e .
revobench visualize
```

The installer fetches a pinned revision of RevoSim from GitHub. The scenes, textures, and policy weights are included in this repository. You don’t need access to the upstream policy repositories.

The viewer opens `install_dimm_power_on` by default and supports interactive visualization only. The [rendered task videos](docs/TASK_VIDEOS.md) are available separately on GitHub Releases; data recording, trajectory datasets, and evaluation tools are outside the scope of the viewer. All **76 bundled scenes** include interactive skills. Pick a scene from the alphabetical **Scene** menu or use the command line to list scene IDs and open one directly (see [all 76 task IDs & screenshots](docs/TASKS.md)):

```bash
revobench visualize --list
revobench visualize --task cube_reorient
revobench visualize --task assembly_bench
revobench visualize --task make_burger
```

## Mouse controls

In **Direct Control** below the **Viewport**, select **L** or **R**. The right hand is selected by default. Drag an axis or finger button to the left to decrease its value or to the right to increase it. Release to hold the pose. For a single step, click the left or right half of the button.

| Control | Motion | Step per click |
| --- | --- | --- |
| X, Y, Z | Move the base of the palm along a world axis | 2 mm |
| Rx, Ry, Rz | Rotate about a world axis through the base of the palm | 1° |
| Thumb, Index, Middle, Ring, Little | Extend or flex one finger by moving its MCP, PIP, and DIP joints together | 2° per joint |

The viewer checks the robot’s link meshes along the drag path. If a motion would cause a new self-collision or exceed the arm’s reach, the control bar shows **Limit** and the robot holds the last valid pose.

Scene objects stay fixed during manual control and do not block hand motion. Use **Skills** to grasp and move objects. **Reset** stops the active skill and restores the initial pose. Switching scenes also clears manual adjustments.

## Task taxonomy (DTCH)

Every bundled scene is annotated with a four-axis **DTCH** capability profile (`1`–`4` per axis) rating what robust execution requires—not empirical model pass rates, and **never summed into a single difficulty score**. Multi-stage tasks also record per-stage milestones (`Peak + Stage Profile`). All `T` levels are currently marked `estimated` pending comparable tactile vs. non-tactile ablations.

| Axis | Capability rated (`1` → `4`) | L1 | L2 | L3 | L4 | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **D · Dexterity** | Fixed grip / push → multi-finger stability → distinct finger roles → active in-hand motion | 19 | 44 | 9 | 4 | 76 |
| **T · Tactile demand** | Visual geometry suffices → discrete contact/stop → continuous load/slip control → hidden-property probing | 4 | 37 | 35 | 0 | 76 |
| **C · Coordination** | Single-hand → independent dual-hand → bracing / shared carry / handover → real-time bidirectional coupling | 23 | 16 | 29 | 8 | 76 |
| **H · Horizon & state** | Single goal → short linked sequence → ≥3 stages with preserved state/buffer → constrained planning/recovery | 17 | 50 | 8 | 1 | 76 |

See the [**Task Taxonomy & DTCH Rubric**](docs/TASK_TAXONOMY.md) for level definitions, calibration veto rules, and public anchors; [**configs/tasks/dtch_scores.json**](configs/tasks/dtch_scores.json) for machine-readable scores, stages, and rationales; and [**docs/TASKS.md**](docs/TASKS.md) to browse every task with its DTCH code.

## Skills

[![Browse all 76 tasks with screenshots and skill notes](https://img.shields.io/badge/RevoBench-Browse%20All%2076%20Tasks%20%26%20Skills%20%E2%86%92-0A66C2?style=for-the-badge)](docs/TASKS.md)

Choose an action under **Skills** below the **Viewport**. For multi-step skills, the next button becomes available when the previous step succeeds. Scenes with **Run All** / **Finish All** can chain all remaining steps continuously while preserving physical state between steps. You can take over with the mouse or use **Reset** to restore the scene and retry.

Click any task below to jump to its screenshot, launch command, skill controls, and detailed notes in [**docs/TASKS.md**](docs/TASKS.md):

| Scene | Task ID | Controls |
| --- | --- | --- |
| [Assembly Bench](docs/TASKS.md#assembly_bench) | `assembly_bench` | Thread Nut, Mesh Gear, Insert Plug |
| [Bakery Tongs](docs/TASKS.md#bakery_tongs) | `bakery_tongs` | Pick Up Tongs → First Loaf → Second Loaf → Return Tongs |
| [Beanbag Toss](docs/TASKS.md#beanbag_toss) | `beanbag_toss` | Continuous Toss, Left → Right, Right → Left, Pick Up L, Pick Up R |
| [Bun Weighing](docs/TASKS.md#bun_weighing) | `bun_weighing` | Target (g) (12, 24, 36, 50) → Execute, Add One, Remove One |
| [Carry Dutch Oven](docs/TASKS.md#carry_dutch_oven) | `carry_dutch_oven` | Carry Pot |
| [Coffee Handle Turn](docs/TASKS.md#coffee_handle_turn) | `coffee_handle_turn` | Unlock & Relock |
| [Coin Roll](docs/TASKS.md#coin_roll) | `coin_roll` | Left Hand / Right Hand + Roll Left, Roll Right, Toss to L, Toss to R |
| [Concert Cello](docs/TASKS.md#concert_cello) | `concert_cello` | Bach · BWV 1007 |
| [Concert Harp](docs/TASKS.md#concert_harp) | `concert_harp` | Play Canon in D |
| [Cube · Single Hand](docs/TASKS.md#cube_reorient) | `cube_reorient` | Examples / Random 3 / Random 6 → Scramble → Solve |
| [Scrub Cup Interior](docs/TASKS.md#daily_tabletop_scrub_cup_interior) | `daily_tabletop_scrub_cup_interior` | Scrub cup interior |
| [Sweep Waste Into Dustpan](docs/TASKS.md#daily_tabletop_sweep_waste_into_dustpan) | `daily_tabletop_sweep_waste_into_dustpan` | Sweep into Pan |
| [Unscrew Bottle Cap](docs/TASKS.md#daily_tabletop_unscrew_bottle_cap) | `daily_tabletop_unscrew_bottle_cap` | Unscrew bottle cap |
| [Desk Books](docs/TASKS.md#desk_books) | `desk_books` | Run All / Finish All or Close Book → Shelve Orbit → Shelve Atlas → Shelve Alpine |
| [Desk Cup](docs/TASKS.md#desk_cup) | `desk_cup` | Run All / Finish All or Store Scoop → Remove Lid → Hang Cup |
| [Desk Drawer](docs/TASKS.md#desk_drawer) | `desk_drawer` | Run All / Finish All or Clear Paper → Open Drawer → Store Eraser → Store Stapler → Close Drawer |
| [Desk Glasses](docs/TASKS.md#desk_glasses) | `desk_glasses` | Run All / Finish All or Fold Temples → Store Glasses |
| [Desk Organization](docs/TASKS.md#desk_organization) | `desk_organization` | Run All / Finish All or Paper 1 → Paper 2 → Phone → Headphones → Light Off |
| [Desk Pens](docs/TASKS.md#desk_pens) | `desk_pens` | Run All / Finish All or Cap & Store → Blue Pen → Amber Pen → Green Pen |
| [DJ Turntable](docs/TASKS.md#dj_turntable) | `dj_turntable` | DJ Set |
| [Double Dice Reorient](docs/TASKS.md#double_dice_reorient) | `double_dice_reorient` | Left (1–6), Right (1–6) → Turn |
| [Drumkit](docs/TASKS.md#drumkit) | `drumkit` | Rock Groove |
| [Fasten Screw](docs/TASKS.md#fasten_screw) | `fasten_screw` | Pick Up → Fasten → Dock |
| [Folder Store Pen](docs/TASKS.md#folder_store_pen) | `folder_store_pen` | Lift Pen → Open → Store Pen → Close |
| [Fridge Drinks](docs/TASKS.md#fridge_drinks) | `fridge_drinks` | Open Door → Take Orange → Take Lime → Close Door |
| [Fruit Basket](docs/TASKS.md#fruit_basket) | `fruit_basket` | Fill Basket |
| [Hammer](docs/TASKS.md#hammer) | `hammer` | Pick Up Hammer → Drive Nail |
| [Insert Peg](docs/TASKS.md#insert_peg) | `insert_peg` | Insert Peg |
| [Insert Pen](docs/TASKS.md#insert_pen) | `insert_pen` | Insert Pen |
| [Insert Pipette](docs/TASKS.md#insert_pipette) | `insert_pipette` | Insert Pipette |
| [Install DIMM Power On](docs/TASKS.md#install_dimm_power_on) | `install_dimm_power_on` | Install DIMM → Power On |
| [Kitchen](docs/TASKS.md#kitchen) | `kitchen` | Serve from Wok |
| [Lift Bucket](docs/TASKS.md#lift_bucket) | `lift_bucket` | Carry Bucket |
| [Lift Carton](docs/TASKS.md#lift_carton) | `lift_carton` | Refresh Target, Move Carton |
| [Lift Kettle Lid](docs/TASKS.md#lift_kettle_lid) | `lift_kettle_lid` | Lift Lid → Lower Lid |
| [Lift Pot Lid](docs/TASKS.md#lift_pot_lid) | `lift_pot_lid` | Lift Lid → Lower Lid |
| [Make Burger](docs/TASKS.md#make_burger) | `make_burger` | Run All / Finish All or Base → Patty → Cheese → Tomato → Lettuce → Top |
| [Open Book](docs/TASKS.md#open_book) | `open_book` | Take Book → Set Down → Open |
| [Open Fridge](docs/TASKS.md#open_fridge) | `open_fridge` | Open Fridge |
| [Open Stapler](docs/TASKS.md#open_stapler) | `open_stapler` | Open → Load Strip → Close |
| [Pen Spin](docs/TASKS.md#pen_spin) | `pen_spin` | Grasp & Start, Forward, Reverse, Stop |
| [Plug Charger](docs/TASKS.md#plug_charger) | `plug_charger` | Plug In |
| [Power Drill](docs/TASKS.md#power_drill) | `power_drill` | Pick Up Drill → Align → Put Back |
| [Erase Board](docs/TASKS.md#proposal_05_erase_board) | `proposal_05_erase_board` | Erase board |
| [Turn Bread](docs/TASKS.md#proposal_07_turn_bread) | `proposal_07_turn_bread` | Turn bread |
| [Extract Brushpen](docs/TASKS.md#proposal_16_extract_brushpen) | `proposal_16_extract_brushpen` | Extract brushpen |
| [Pack Tetris](docs/TASKS.md#proposal_24_pack_tetris) | `proposal_24_pack_tetris` | Pack pieces |
| [Reindex Tubes](docs/TASKS.md#proposal_27_reindex_tubes) | `proposal_27_reindex_tubes` | Swap tubes |
| [Extract L Piece](docs/TASKS.md#proposal_28_extract_l_piece) | `proposal_28_extract_l_piece` | Turn through gap |
| [Extract Bottom Book](docs/TASKS.md#proposal_31_bottom_book) | `proposal_31_bottom_book` | Unload and pull |
| [Two Bottles One Grasp](docs/TASKS.md#proposal_38_two_bottles_one_grasp) | `proposal_38_two_bottles_one_grasp` | Move both bottles |
| [Hat Brim Handover](docs/TASKS.md#proposal_40_hat_brim) | `proposal_40_hat_brim` | Regrip and turn |
| [Roll and Catch](docs/TASKS.md#proposal_43_roll_and_catch) | `proposal_43_roll_and_catch` | Roll and catch |
| [Stamp Notebook](docs/TASKS.md#proposal_50_stamp_notebook) | `proposal_50_stamp_notebook` | Stamp notebook |
| [Two Tools Apple](docs/TASKS.md#proposal_52_two_tools_apple) | `proposal_52_two_tools_apple` | Transfer apple |
| [Roller Sponge](docs/TASKS.md#proposal_55_roller_sponge) | `proposal_55_roller_sponge` | Roll over sponge |
| [Wipe Plate Faces](docs/TASKS.md#proposal_58_wipe_plate_faces) | `proposal_58_wipe_plate_faces` | Wipe both faces |
| [Ball Plate Level](docs/TASKS.md#proposal_63_ball_plate_level) | `proposal_63_ball_plate_level` | Carry the plate |
| [Book Ramp Ball](docs/TASKS.md#proposal_65_book_ramp_ball) | `proposal_65_book_ramp_ball` | Build ramp and roll |
| [Meter Dice Cup](docs/TASKS.md#proposal_71_meter_dice_cup) | `proposal_71_meter_dice_cup` | Pour one at a time |
| [Cup to Cup Ball](docs/TASKS.md#proposal_72_cup_to_cup_ball) | `proposal_72_cup_to_cup_ball` | Pour golf ball |
| [Can Pyramid](docs/TASKS.md#proposal_75_can_pyramid) | `proposal_75_can_pyramid` | Stack cans |
| [Utensil Safe Handover](docs/TASKS.md#proposal_76_utensil_safe_handover) | `proposal_76_utensil_safe_handover` | Hand over knife safely |
| [Loaded Skillet Support](docs/TASKS.md#proposal_91_loaded_skillet_support) | `proposal_91_loaded_skillet_support` | Move loaded skillet |
| [Pull Jenga Block](docs/TASKS.md#pull_jenga_block) | `pull_jenga_block` | Probe → Extract → Stack |
| [Putt Golf Ball](docs/TASKS.md#putt_golf_ball) | `putt_golf_ball` | Bimanual golf putt |
| [Rotate Knob](docs/TASKS.md#rotate_knob) | `rotate_knob` | Turn Knob |
| [Slide Utility Knife](docs/TASKS.md#slide_utility_knife) | `slide_utility_knife` | Extend and Retract |
| [Solve Burr Puzzle](docs/TASKS.md#solve_burr_puzzle) | `solve_burr_puzzle` | Brace → Pull Key → Park Key → Lift Post |
| [SOP Lab Pipetting](docs/TASKS.md#sop_lab_pipetting) | `sop_lab_pipetting` | Pick Up → Press → Dock |
| [Stack Blocks](docs/TASKS.md#stack_blocks) | `stack_blocks` | Stack Cylinder → Stack Cube |
| [Swap DSLR Lens](docs/TASKS.md#swap_dslr_lens) | `swap_dslr_lens` | Remove 50mm → Mount 85mm |
| [Tie Cow Hitch](docs/TASKS.md#tie_cow_hitch) | `tie_cow_hitch` | Tie cow hitch |
| [Type Text](docs/TASKS.md#type_text) | `type_text` | Text field → Type |
| [Unroll Bamboo Mat](docs/TASKS.md#unroll_bamboo_mat) | `unroll_bamboo_mat` | Unroll bamboo mat |
| [Wooden Labyrinth](docs/TASKS.md#wooden_labyrinth) | `wooden_labyrinth` | Lift Board → Guide Marble → Set Down |

## Cameras and touch

The main viewport keeps a wide view of the scene. Switching tabs changes only the panel on the right.

- **Cameras** shows the head and both wrist camera feeds together.
- **Tactile** combines optical tactile sensing at all ten fingertips with piezoresistive sensing across both hands.
  - **Fingertips.** Select a tile to inspect the peak contact depth for that finger. Yellow lines show marker displacement at 4× magnification. The depth scale spans 0–4 mm. The peak readout shows the measured value.
    Contact can be carried by the finger bases or palm, so a stable grasp may have zero fingertip depth. Depth and Marker describe only the fingertip pads.
  - **Hands.** The dots map sensing points on the fingertips, finger pads, sides of the fingers, and palms. Both hands use the same scale and an open-hand reference pose. Cyan indicates no response. Stronger responses progress through yellow to red.
  - **Sample.** Click a dot or drag the slider to select a RevoSim sample (0–518). A ring marks the selected point. The label identifies its region and RevoBench **MT** channel (0–450). Hover over **MT** to compare channel readings, open-hand coordinates, and peak values for both hands. Spatial diffusion can produce values above 1. Do not interpret these readings as newtons or pascals.

**Tactile Target** selects the contact target for each hand. RevoSim MT pressure is unitless and is shown independently from any task controller's normal contact loads.

The viewer uses the current poses of the finger segments and the target to compute tactile feedback with RevoSim MT’s TacMap, HydroShear, and WarpSDF. Switching scenes or opening the tactile panel for the first time may take a moment.

## Ubuntu setup

The reference setup uses Ubuntu 22.04 or 24.04, an RTX 5090, Python 3.11, Isaac Sim 5.1, and Isaac Lab 2.3.2. Use an Ubuntu desktop session with an NVIDIA GPU. Follow the [Isaac Sim installation guide](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) to set up the driver, then run the following commands from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab rev-parse HEAD | grep -qx 37ddf626871758333d6ed89cf64ad702aef127d0 && \
  python -m pip install -e ../IsaacLab/source/isaaclab
```

Return to [Quick start](#quick-start) to install and launch the viewer. Direct dependencies are pinned in [pyproject.toml](pyproject.toml), including RevoSim at [c862db2](https://github.com/BrainCoTech/RevoSim/tree/c862db29a964422721e231533a80078181d381a5).

You can verify the bundled assets with Python 3.11 alone, without launching Isaac Sim.

```bash
python tools/asset_sources.py check
```

## License and assets

The original RevoBench code is licensed under [Apache-2.0](LICENSE). Third-party models, calibration files, textures, and policies retain their own terms. PartNet-Mobility restricts commercial use. Historical releases that include the ManiTwin bowl remain subject to its terms. Before using or redistributing the assets, review the [NOTICE](NOTICE) and [asset catalog (in Chinese)](docs/ASSET_CATALOG.md) for pinned versions, download sources, and permissions that still require confirmation.

## Release Roadmap

### Now · Simulation environments and interactive viewer

Run `revobench visualize` to explore the environments. Control the arms and fingers with your mouse or run a built-in policy from **Skills** where available. Follow the camera feeds and tactile feedback in the same interface.

### Next · Sample data and more task environments

We’ll release sample data for more tasks, including robot trajectories. We’ll also refine contact parameters and initial object layouts as we open more environments for policy fine-tuning.

### Planned · Success criteria and evaluation data

We’ll publish success criteria for each task, followed by evaluation data for baseline policies. We’ll include policy inputs and evaluation settings so you can compare results under the same conditions.

Follow the [project roadmap](https://braincotech.github.io/revobench-web/#roadmap) for updates.
