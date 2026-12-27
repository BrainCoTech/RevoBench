# RevoBench Tasks & Skills

**English** | [简体中文](TASKS.zh-CN.md) · [← Back to README](../README.md)

RevoBench currently bundles **74 interactive Isaac Sim scenes**, every one with built-in **Skills** and live camera & RevoSim MT tactile feedback. See the [Task Taxonomy & DTCH Rubric](TASK_TAXONOMY.md) to interpret each code.

> **How to use**: Run `revobench visualize --task <task_id>` or pick any scene from the alphabetical **Scene** dropdown. Multi-step skills unlock the next button once the previous step succeeds; scenes with **Run All** / **Finish All** can chain all steps continuously. You can take over with mouse **Direct Control** at any time, or press **Reset** to restore the initial layout. All scenes run locally in Isaac Sim 5.1.0 PhysX (except `beanbag_toss`, which resolves contacts in MuJoCo at 480 Hz and renders in Isaac Sim).

## Quick Index

| # | Task | Task ID | DTCH | Skills |
| ---: | --- | --- | --- | --- |
| 1 | [Assembly Bench](#assembly_bench) | `assembly_bench` | `D3-T3-C2-H2` | `Thread Nut`, `Mesh Gear`, `Insert Plug` (any order) |
| 2 | [Bakery Tongs](#bakery_tongs) | `bakery_tongs` | `D3-T2-C1-H2` | `Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs` |
| 3 | [Beanbag Toss](#beanbag_toss) | `beanbag_toss` | `D2-T3-C4-H2` | `Continuous Toss`, `Left → Right`, `Right → Left`, `Pick Up L`, `Pick Up R` |
| 4 | [Bun Weighing](#bun_weighing) | `bun_weighing` | `D3-T2-C1-H2` | `Target (g)` (`12`, `24`, `36`, `50`) → `Execute`, `Add One`, `Remove One` |
| 5 | [Carry Dutch Oven](#carry_dutch_oven) | `carry_dutch_oven` | `D2-T2-C3-H1` | `Carry Pot` |
| 6 | [Coffee Handle Turn](#coffee_handle_turn) | `coffee_handle_turn` | `D1-T2-C1-H1` | `Turn Handle` → `Return Handle` |
| 7 | [Coin Roll](#coin_roll) | `coin_roll` | `D4-T3-C4-H2` | `Left Hand` / `Right Hand` + `Roll Left`, `Roll Right`, `Toss to L`, `Toss to R` |
| 8 | [Cube · Single Hand](#cube_reorient) | `cube_reorient` | `D4-T3-C1-H4` | `Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve` |
| 9 | [Cup Hang](#cup_hang) | `cup_hang` | `D2-T2-C1-H1` | `Hang Cup` |
| 10 | [Scrub Cup Interior](#daily_tabletop_scrub_cup_interior) | `daily_tabletop_scrub_cup_interior` | `D2-T3-C3-H2` | `Scrub cup interior` |
| 11 | [Sweep Waste Into Dustpan](#daily_tabletop_sweep_waste_into_dustpan) | `daily_tabletop_sweep_waste_into_dustpan` | `D2-T3-C3-H2` | `Sweep into Pan` |
| 12 | [Unscrew Bottle Cap](#daily_tabletop_unscrew_bottle_cap) | `daily_tabletop_unscrew_bottle_cap` | `D2-T3-C3-H2` | `Unscrew bottle cap` |
| 13 | [Desk Books](#desk_books) | `desk_books` | `D1-T2-C3-H2` | `Run All` / `Finish All` or `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine` |
| 14 | [Desk Cup](#desk_cup) | `desk_cup` | `D2-T2-C1-H2` | `Run All` / `Finish All` or `Store Scoop` → `Remove Lid` → `Hang Cup` |
| 15 | [Desk Drawer](#desk_drawer) | `desk_drawer` | `D1-T2-C2-H2` | `Run All` / `Finish All` or `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer` |
| 16 | [Desk Glasses](#desk_glasses) | `desk_glasses` | `D1-T2-C3-H2` | `Run All` / `Finish All` or `Fold Temples` → `Store Glasses` |
| 17 | [Desk Organization](#desk_organization) | `desk_organization` | `D1-T2-C2-H2` | `Run All` / `Finish All` or `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off` |
| 18 | [Desk Pens](#desk_pens) | `desk_pens` | `D1-T2-C3-H2` | `Run All` / `Finish All` or `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen` |
| 19 | [DJ Turntable](#dj_turntable) | `dj_turntable` | `D1-T2-C2-H2` | `DJ Set` |
| 20 | [Double Dice Reorient](#double_dice_reorient) | `double_dice_reorient` | `D4-T3-C2-H1` | `Left` (`1`–`6`), `Right` (`1`–`6`) → `Turn` |
| 21 | [Fasten Screw](#fasten_screw) | `fasten_screw` | `D3-T3-C1-H2` | `Pick Up` → `Fasten` → `Dock` |
| 22 | [Fold Glasses](#fold_glasses) | `fold_glasses` | `D1-T2-C3-H2` | `Fold Temples` → `Lift & Place` |
| 23 | [Folder Store Pen](#folder_store_pen) | `folder_store_pen` | `D1-T2-C2-H3` | `Lift Pen` → `Open` → `Store Pen` → `Close` |
| 24 | [Fridge Drinks](#fridge_drinks) | `fridge_drinks` | `D2-T2-C2-H2` | `Open Door` → `Take Orange` → `Take Lime` → `Close Door` |
| 25 | [Fruit Basket](#fruit_basket) | `fruit_basket` | `D1-T1-C2-H1` | `Fill Basket` |
| 26 | [Hammer](#hammer) | `hammer` | `D2-T2-C1-H1` | `Pick Up Hammer` → `Drive Nail` |
| 27 | [Insert Peg](#insert_peg) | `insert_peg` | `D1-T2-C1-H1` | `Insert Peg` |
| 28 | [Insert Pen](#insert_pen) | `insert_pen` | `D1-T1-C1-H1` | `Insert Pen` |
| 29 | [Insert Pipette](#insert_pipette) | `insert_pipette` | `D2-T2-C1-H1` | `Insert Pipette` |
| 30 | [Install DIMM Power On](#install_dimm_power_on) | `install_dimm_power_on` | `D1-T2-C3-H2` | `Install DIMM` → `Power On` |
| 31 | [Kitchen](#kitchen) | `kitchen` | `D1-T1-C1-H1` | `Move Potato` → `Move Meat 1` → `Move Meat 2` |
| 32 | [Lift Bucket](#lift_bucket) | `lift_bucket` | `D1-T2-C1-H2` | `Carry Bucket` |
| 33 | [Lift Carton](#lift_carton) | `lift_carton` | `D1-T3-C3-H1` | `Refresh Target`, `Move Carton` |
| 34 | [Lift Kettle Lid](#lift_kettle_lid) | `lift_kettle_lid` | `D1-T2-C1-H1` | `Lift Lid` → `Lower Lid` |
| 35 | [Lift Pot Lid](#lift_pot_lid) | `lift_pot_lid` | `D2-T2-C1-H2` | `Lift Lid` → `Lower Lid` |
| 36 | [Make Burger](#make_burger) | `make_burger` | `D1-T1-C2-H2` | `Run All` / `Finish All` or `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top` |
| 37 | [Marker Capping](#marker_capping) | `marker_capping` | `D1-T2-C3-H2` | `Cap & Store` |
| 38 | [Open Book](#open_book) | `open_book` | `D1-T2-C3-H2` | `Take Book` → `Set Down` → `Open` |
| 39 | [Open Fridge](#open_fridge) | `open_fridge` | `D2-T2-C1-H1` | `Open Fridge` |
| 40 | [Open Stapler](#open_stapler) | `open_stapler` | `D1-T2-C1-H1` | `Open` → `Close` |
| 41 | [Pen Spin](#pen_spin) | `pen_spin` | `D4-T3-C1-H1` | `Grasp & Start`, `Forward`, `Reverse`, `Stop` |
| 42 | [Plug Charger](#plug_charger) | `plug_charger` | `D1-T2-C1-H1` | `Plug In` |
| 43 | [Power Drill](#power_drill) | `power_drill` | `D2-T2-C1-H2` | `Pick Up Drill` → `Align` → `Put Back` |
| 44 | [Precision Weighing](#precision_weighing) | `precision_weighing` | `D1-T2-C2-H2` | `Target (g)` (`1`–`100`, default `50`) → `Execute` |
| 45 | [Erase Board](#proposal_05_erase_board) | `proposal_05_erase_board` | `D2-T3-C3-H2` | `Erase board` |
| 46 | [Turn Bread](#proposal_07_turn_bread) | `proposal_07_turn_bread` | `D2-T3-C4-H2` | `Turn bread` |
| 47 | [Extract Brushpen](#proposal_16_extract_brushpen) | `proposal_16_extract_brushpen` | `D2-T3-C3-H2` | `Extract brushpen` |
| 48 | [Pack Tetris](#proposal_24_pack_tetris) | `proposal_24_pack_tetris` | `D2-T2-C2-H2` | `Pack pieces` |
| 49 | [Reindex Tubes](#proposal_27_reindex_tubes) | `proposal_27_reindex_tubes` | `D1-T2-C1-H3` | `Swap tubes` |
| 50 | [Extract L Piece](#proposal_28_extract_l_piece) | `proposal_28_extract_l_piece` | `D2-T1-C1-H1` | `Turn through gap` |
| 51 | [Extract Bottom Book](#proposal_31_bottom_book) | `proposal_31_bottom_book` | `D2-T3-C3-H3` | `Unload and pull` |
| 52 | [Two Bottles One Grasp](#proposal_38_two_bottles_one_grasp) | `proposal_38_two_bottles_one_grasp` | `D3-T2-C1-H1` | `Move both bottles` |
| 53 | [Hat Brim Handover](#proposal_40_hat_brim) | `proposal_40_hat_brim` | `D2-T3-C3-H2` | `Regrip and turn` |
| 54 | [Roll and Catch](#proposal_43_roll_and_catch) | `proposal_43_roll_and_catch` | `D2-T2-C3-H2` | `Roll and catch` |
| 55 | [Stamp Notebook](#proposal_50_stamp_notebook) | `proposal_50_stamp_notebook` | `D2-T2-C1-H2` | `Stamp notebook` |
| 56 | [Two Tools Apple](#proposal_52_two_tools_apple) | `proposal_52_two_tools_apple` | `D2-T3-C4-H2` | `Transfer apple` |
| 57 | [Roller Sponge](#proposal_55_roller_sponge) | `proposal_55_roller_sponge` | `D2-T3-C3-H2` | `Roll over sponge` |
| 58 | [Wipe Plate Faces](#proposal_58_wipe_plate_faces) | `proposal_58_wipe_plate_faces` | `D2-T3-C3-H3` | `Wipe both faces` |
| 59 | [Ball Plate Level](#proposal_63_ball_plate_level) | `proposal_63_ball_plate_level` | `D2-T3-C4-H1` | `Carry the plate` |
| 60 | [Book Ramp Ball](#proposal_65_book_ramp_ball) | `proposal_65_book_ramp_ball` | `D2-T2-C2-H2` | `Build ramp and roll` |
| 61 | [Meter Dice Cup](#proposal_71_meter_dice_cup) | `proposal_71_meter_dice_cup` | `D2-T3-C2-H2` | `Pour one at a time` |
| 62 | [Cup to Cup Ball](#proposal_72_cup_to_cup_ball) | `proposal_72_cup_to_cup_ball` | `D2-T2-C3-H2` | `Pour golf ball` |
| 63 | [Can Pyramid](#proposal_75_can_pyramid) | `proposal_75_can_pyramid` | `D1-T2-C2-H2` | `Stack cans` |
| 64 | [Utensil Safe Handover](#proposal_76_utensil_safe_handover) | `proposal_76_utensil_safe_handover` | `D2-T3-C3-H2` | `Hand over knife safely` |
| 65 | [Loaded Skillet Support](#proposal_91_loaded_skillet_support) | `proposal_91_loaded_skillet_support` | `D2-T3-C3-H1` | `Move loaded skillet` |
| 66 | [Pull Jenga Block](#pull_jenga_block) | `pull_jenga_block` | `D1-T3-C3-H3` | `Probe` → `Extract` → `Stack` |
| 67 | [Rotate Knob](#rotate_knob) | `rotate_knob` | `D2-T3-C1-H1` | `Turn Knob` |
| 68 | [Slide Utility Knife](#slide_utility_knife) | `slide_utility_knife` | `D3-T2-C3-H1` | `Extend and Retract` |
| 69 | [Solve Burr Puzzle](#solve_burr_puzzle) | `solve_burr_puzzle` | `D2-T3-C3-H3` | `Brace` → `Pull Key` → `Park Key` → `Lift Post` |
| 70 | [SOP Lab Pipetting](#sop_lab_pipetting) | `sop_lab_pipetting` | `D3-T2-C1-H2` | `Pick Up` → `Press` → `Dock` |
| 71 | [Stack Blocks](#stack_blocks) | `stack_blocks` | `D1-T2-C1-H2` | `Stack Cube` → `Add Cylinder` |
| 72 | [Swap DSLR Lens](#swap_dslr_lens) | `swap_dslr_lens` | `D2-T3-C3-H3` | `Remove 50mm` → `Mount 85mm` |
| 73 | [Type Text](#type_text) | `type_text` | `D1-T2-C2-H2` | `Text field` → `Type` |
| 74 | [Wooden Labyrinth](#wooden_labyrinth) | `wooden_labyrinth` | `D2-T3-C4-H2` | `Lift Board` → `Guide Marble` → `Set Down` |

## All Tasks

---

<a id="assembly_bench"></a>

### Assembly Bench (`assembly_bench`)

[![Assembly Bench](images/tasks/assembly_bench.jpg)](images/tasks/assembly_bench.jpg)

- **Launch**: `revobench visualize --task assembly_bench`
- **DTCH**: `D3-T3-C2-H2`
- [Download full task recording · 0:50.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/assembly_bench.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Thread Nut`, `Mesh Gear`, `Insert Plug` (any order)
- **What it does**: Three composable manipulation stations on one workbench: **Thread Nut** rolls a nut onto a threaded bolt using two bursts of left thumb-and-index strokes (constant arm target per burst), while **Mesh Gear** and **Insert Plug** seat the 40-tooth center gear and keyed plug with an opposing right thumb.
- **Good to know**: Runs in Isaac Sim 5.1.0 PhysX at 480 Hz with 60 Hz closed-loop joint targets; completed parts remain in the same scene while remaining station buttons re-enable, and both hands track the active workpiece via RevoSim MT (`nut`, `gear40`, `plug`). Verified across all 3 singles, 6 pairs, and 6 full three-step permutations (~49.3 s simulation time; nut turns ~5.36 revolutions / 21.5 mm advance). **Reset** restores all three stations.

---

<a id="bakery_tongs"></a>

### Bakery Tongs (`bakery_tongs`)

[![Bakery Tongs](images/tasks/bakery_tongs.jpg)](images/tasks/bakery_tongs.jpg)

- **Launch**: `revobench visualize --task bakery_tongs`
- **DTCH**: `D3-T2-C1-H2`
- [Download full task recording · 0:38.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/bakery_tongs.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs`
- **What it does**: Picks up spring-hinged bakery tongs from a stand with the right hand, squeezes both arms directly with thumb and fingers to transfer a plain loaf and then a sesame loaf onto the serving tray, and returns the tongs.
- **Good to know**: Contact-driven PhysX skill in a fixed layout with two independent 38 g rigid loaves and a rear hinge spring that reopens the jaws as fingers relax. Each transfer verifies simultaneous two-jaw contact while lifted clear of the board and stable tray support after release.

---

<a id="beanbag_toss"></a>

### Beanbag Toss (`beanbag_toss`)

[![Beanbag Toss](images/tasks/beanbag_toss.jpg)](images/tasks/beanbag_toss.jpg)

- **Launch**: `revobench visualize --task beanbag_toss`
- **DTCH**: `D2-T3-C4-H2`
- [Download full task recording · 0:17.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/beanbag_toss.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Continuous Toss`, `Left → Right`, `Right → Left`, `Pick Up L`, `Pick Up R`
- **What it does**: Throws a beanbag between the robot's left and right palms, picks it up from fixed left or right tabletop spots with palm-up recovery, or chains six alternating catches with **Continuous Toss**.
- **Good to know**: All five buttons share a vision-and-touch DAgger student policy (60 Hz) taking 256×192 head RGB, six normal loads per hand (five fingers + palm, in N), and its own command history—no privileged object state, measured joint angles, button IDs, or demo videos. Contacts are resolved in MuJoCo at 480 Hz and rendered in Isaac Sim; physical state and policy memory persist across chained buttons. Use **Reset** after a drop.

---

<a id="bun_weighing"></a>

### Bun Weighing (`bun_weighing`)

[![Bun Weighing](images/tasks/bun_weighing.jpg)](images/tasks/bun_weighing.jpg)

- **Launch**: `revobench visualize --task bun_weighing`
- **DTCH**: `D3-T2-C1-H2`
- [Download full task recording · 1:09.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/bun_weighing.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Target (g)` (`12`, `24`, `36`, `50`) → `Execute`, `Add One`, `Remove One`
- **What it does**: Uses handheld lever-actuated spring tongs in the right hand to move buns (three 12 g buns and one 14 g bun) between a plate and a live scale—either automatically to a target weight with **Execute** or one bun at a time with **Add One** / **Remove One**.
- **Good to know**: Four fingers grip the handle while the thumb presses the lever to close the jaws; springs reopen them on release. Every transfer checks two-jaw suspension and waits for a 0.5 s settled scale reading within 0.25 g of expected net weight. Between single-bun steps the robot holds the tongs ready above the workspace and docks them when done.

---

<a id="carry_dutch_oven"></a>

### Carry Dutch Oven (`carry_dutch_oven`)

[![Carry Dutch Oven](images/tasks/carry_dutch_oven.jpg)](images/tasks/carry_dutch_oven.jpg)

- **Launch**: `revobench visualize --task carry_dutch_oven`
- **DTCH**: `D2-T2-C3-H1`
- [Download Blender video · 1.5× · 16.56 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/02_carry_dutch_oven__bakery.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Carry Pot`
- **What it does**: Grasps both side handles of the Dutch oven bimanually, lifts it clear of the table, carries it forward and to the right, and sets it down.
- **Good to know**: Contact-driven bimanual PhysX skill verifying balanced two-handle lifting and stable placement without hidden attachments.

---

<a id="coffee_handle_turn"></a>

### Coffee Handle Turn (`coffee_handle_turn`)

[![Coffee Handle Turn](images/tasks/coffee_handle_turn.jpg)](images/tasks/coffee_handle_turn.jpg)

- **Launch**: `revobench visualize --task coffee_handle_turn`
- **DTCH**: `D1-T2-C1-H1`
- [Download Blender video · 1.5× · 11.67 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/14_coffee_handle_turn__coast_terrace.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Turn Handle` → `Return Handle`
- **What it does**: Grips the espresso portafilter handle with the right hand, rotates it roughly 30° into the lock position, then turns it back and releases.
- **Good to know**: Two-step contact-driven PhysX skill on an articulated portafilter hinge; **Return Handle** unlocks after **Turn Handle** completes.

---

<a id="coin_roll"></a>

### Coin Roll (`coin_roll`)

[![Coin Roll](images/tasks/coin_roll.jpg)](images/tasks/coin_roll.jpg)

- **Launch**: `revobench visualize --task coin_roll`
- **DTCH**: `D4-T3-C4-H2`
- [Download full task recording · 0:11.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/coin_roll.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Left Hand` / `Right Hand` + `Roll Left`, `Roll Right`, `Toss to L`, `Toss to R`
- **What it does**: Rolls a free coin across four finger backs (three flips per roll) and tosses it directly to the opposite hand for a catch and optional return toss. **Toss to L** / **Toss to R** runs a direct roll-and-throw to the named receiving hand.
- **Good to know**: Runs locally in Isaac Sim 5.1.0 PhysX at 480 Hz with 60 Hz offline open-loop joint trajectories (no RL; does not adapt to arbitrary mid-air disturbances). The viewer checks support order, flips, free flight, and stable catch, and carries over the same free rigid coin across chained actions. Index launches allow a return toss; little-finger launches end on catch. Click **Reset** after a drop.

---

<a id="cube_reorient"></a>

### Cube · Single Hand (`cube_reorient`)

[![Cube · Single Hand](images/tasks/cube_reorient.jpg)](images/tasks/cube_reorient.jpg)

- **Launch**: `revobench visualize --task cube_reorient`
- **DTCH**: `D4-T3-C1-H4`
- [Download full task recording · 0:07.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/cube_reorient.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve`
- **What it does**: Scrambles the Rubik's cube (preset tested starts or 3/6 random quarter turns), then reorients the cube in the right palm and twists individual faces to solve it while both arms move naturally.
- **Good to know**: Combines a Kociemba solver with a bundled PyTorch reorientation policy (`teacher.pt`) and live fingertip/palm tactile rendering.

---

<a id="cup_hang"></a>

### Cup Hang (`cup_hang`)

[![Cup Hang](images/tasks/cup_hang.jpg)](images/tasks/cup_hang.jpg)

- **Launch**: `revobench visualize --task cup_hang`
- **DTCH**: `D2-T2-C1-H1`
- [Download Blender video · 1.5× · 22.28 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/16_cup_hang__pottery.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Hang Cup`
- **What it does**: Grasps the mug on the table, lifts and tilts its opening onto the wooden rack peg, and releases once the rack supports the cup.
- **Good to know**: Contact-driven PhysX skill checking rack support before finger release so the mug remains stably hung.

---

<a id="daily_tabletop_scrub_cup_interior"></a>

### Scrub Cup Interior (`daily_tabletop_scrub_cup_interior`)

[![Scrub Cup Interior](images/tasks/daily_tabletop_scrub_cup_interior.jpg)](images/tasks/daily_tabletop_scrub_cup_interior.jpg)

- **Launch**: `revobench visualize --task daily_tabletop_scrub_cup_interior`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:24.6](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/daily_tabletop_scrub_cup_interior.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Scrub cup interior`
- **What it does**: The left hand steadies a ceramic mug on the table. The right hand picks up a round brush, scrubs the inner wall, then returns the brush to the table.
- **Good to know**: The brush must contact at least three inner-wall quadrants. Both the brush tip and the contact point must sweep at least 270° net around the mug and cover at least 270° under load. Isaac Sim 5.1.0 runs PhysX at 480 Hz. The RevoSim MT target is `Mug + brush`.

---

<a id="daily_tabletop_sweep_waste_into_dustpan"></a>

### Sweep Waste Into Dustpan (`daily_tabletop_sweep_waste_into_dustpan`)

[![Sweep Waste Into Dustpan](images/tasks/daily_tabletop_sweep_waste_into_dustpan.jpg)](images/tasks/daily_tabletop_sweep_waste_into_dustpan.jpg)

- **Launch**: `revobench visualize --task daily_tabletop_sweep_waste_into_dustpan`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:11.8](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/daily_tabletop_sweep_waste_into_dustpan.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Sweep into Pan`
- **What it does**: Both hands take overhand grips on a desktop brush and dustpan, seat the beveled dustpan lip flat against the table, sweep three crumpled paper balls directly over the lip with the bristles in one clean stroke, and withdraw the brush while retaining all three balls inside.
- **Good to know**: Native PhysX (480 Hz) bimanual tabletop skill verifying dorsal-up handle grasps, continuous bristle-on-table pressure, direct bristle-only driving across the lip with zero hand-paper contact or rollback, >5 s settled retention in the pan, and 10-finger RevoSim MT feedback (`Dustpan + brush`).

---

<a id="daily_tabletop_unscrew_bottle_cap"></a>

### Unscrew Bottle Cap (`daily_tabletop_unscrew_bottle_cap`)

[![Unscrew Bottle Cap](images/tasks/daily_tabletop_unscrew_bottle_cap.jpg)](images/tasks/daily_tabletop_unscrew_bottle_cap.jpg)

- **Launch**: `revobench visualize --task daily_tabletop_unscrew_bottle_cap`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:18.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/daily_tabletop_unscrew_bottle_cap.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Unscrew bottle cap`
- **What it does**: The left hand braces a standing cylindrical bottle directly on the desk while the right hand grasps its ribbed blue cap, twists it counterclockwise along real three-start helical threads past mechanical release, lifts the cap clear of the neck, and sets it down separately on the tabletop.
- **Good to know**: Native PhysX (480 Hz) free-body thread unscrewing skill with zero joints or auxiliary blocks; verifies physical thread-pitch coupling and helical ramp loading (with a straight-pull control proving mechanical locking without rotation), continuous bottle desk support (drift ≤20 mm), final separation ≥10 mm, 2 s hands-free rest, and dual-hand RevoSim MT feedback (`Bottle + cap`).

---

<a id="desk_books"></a>

### Desk Books (`desk_books`)

[![Desk Books](images/tasks/desk_books.jpg)](images/tasks/desk_books.jpg)

- **Launch**: `revobench visualize --task desk_books`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 0:59.1](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_books.mp4) · [All five desk tasks](TASK_VIDEOS.md#desk-skills)
- **Skills**: `Run All` / `Finish All` or `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine`
- **What it does**: Closes an open hardback resting across two other books, then bimanually lifts and stacks all three books flat onto the low desk shelf.
- **Good to know**: Part of the six composable **Desk** cleanup scenes; supports one-click **Run All**, step-by-step execution, or **Finish All** mid-way, carrying over physical state between steps. Tactile target switches across `cover`, `book`, `atlas`, and `alpine`.

---

<a id="desk_cup"></a>

### Desk Cup (`desk_cup`)

[![Desk Cup](images/tasks/desk_cup.jpg)](images/tasks/desk_cup.jpg)

- **Launch**: `revobench visualize --task desk_cup`
- **DTCH**: `D2-T2-C1-H2`
- [Download full task recording · 1:25.7](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_cup.mp4) · [All five desk tasks](TASK_VIDEOS.md#desk-skills)
- **Skills**: `Run All` / `Finish All` or `Store Scoop` → `Remove Lid` → `Hang Cup`
- **What it does**: Places the tea scoop and loose cup lid into separate tray compartments, then lifts, turns, and hangs the mug on the tabletop cup rack.
- **Good to know**: Composable **Desk** scene with step-by-step and **Run All** / **Finish All** modes; each step inherits the previous physical state and tracks `scoop`, `lid`, and the cup in the tactile panel.

---

<a id="desk_drawer"></a>

### Desk Drawer (`desk_drawer`)

[![Desk Drawer](images/tasks/desk_drawer.jpg)](images/tasks/desk_drawer.jpg)

- **Launch**: `revobench visualize --task desk_drawer`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 0:45.2](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_drawer.mp4) · [All five desk tasks](TASK_VIDEOS.md#desk-skills)
- **Skills**: `Run All` / `Finish All` or `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer`
- **What it does**: Clears a paper ball blocking the desk drawer, pulls the drawer open, stores the eraser (left hand) and pocket stapler (right hand) inside, then pushes the drawer shut.
- **Good to know**: Five-step composable **Desk** scene with passive sliding drawer physics, **Run All** / **Finish All** chaining, and automatic tactile target switching across all objects.

---

<a id="desk_glasses"></a>

### Desk Glasses (`desk_glasses`)

[![Desk Glasses](images/tasks/desk_glasses.jpg)](images/tasks/desk_glasses.jpg)

- **Launch**: `revobench visualize --task desk_glasses`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 0:30.3](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_glasses.mp4) · [All five desk tasks](TASK_VIDEOS.md#desk-skills)
- **Skills**: `Run All` / `Finish All` or `Fold Temples` → `Store Glasses`
- **What it does**: Folds both articulated eyeglass temples inward, grips the frame at both ends bimanually, and lowers the folded glasses into an open shallow case.
- **Good to know**: Composable **Desk** scene with passive temple hinges and contact-verified placement inside the case; supports **Run All** and **Finish All**.

---

<a id="desk_organization"></a>

### Desk Organization (`desk_organization`)

[![Desk Organization](images/tasks/desk_organization.jpg)](images/tasks/desk_organization.jpg)

- **Launch**: `revobench visualize --task desk_organization`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 1:04.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/desk_organization.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off`
- **What it does**: Drops two paper balls into the desk bin one by one, docks the smartphone on its charging stand, hangs the over-ear headphones on their stand, and presses the spring lamp switch with the left index finger to turn off the light.
- **Good to know**: Five-step composable **Desk** scene with physical switch actuation, **Run All** / **Finish All**, and per-step tactile target switching (`paper_ball_2`, `paper_ball_1`, `smartphone`, `over_ear_headphones`, `switch_key`).

---

<a id="desk_pens"></a>

### Desk Pens (`desk_pens`)

[![Desk Pens](images/tasks/desk_pens.jpg)](images/tasks/desk_pens.jpg)

- **Launch**: `revobench visualize --task desk_pens`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 1:22.5](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_pens.mp4) · [All five desk tasks](TASK_VIDEOS.md#desk-skills)
- **Skills**: `Run All` / `Finish All` or `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen`
- **What it does**: Bimanually caps a loose marker and stores it in the cup, then picks up three scattered pens and inserts each into its color-matched organizer well.
- **Good to know**: Four-step composable **Desk** scene combining bimanual capping with color-sorted insertion; supports **Run All** / **Finish All** and tracks each pen in the tactile panel.

---

<a id="dj_turntable"></a>

### DJ Turntable (`dj_turntable`)

[![DJ Turntable](images/tasks/dj_turntable.jpg)](images/tasks/dj_turntable.jpg)

- **Launch**: `revobench visualize --task dj_turntable`
- **DTCH**: `D1-T2-C2-H2`
- [Download Blender video · 1.5× · 14.41 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/07_dj_turntable__jazz.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `DJ Set`
- **What it does**: Scratches the turntable platter back and forth with the left hand while tapping four rhythm drum pads in sequence with the right hand.
- **Good to know**: Bimanual coordinated contact-driven PhysX skill exercising simultaneous continuous rubbing (left) and discrete tapping (right).

---

<a id="double_dice_reorient"></a>

### Double Dice Reorient (`double_dice_reorient`)

[![Double Dice Reorient](images/tasks/double_dice_reorient.jpg)](images/tasks/double_dice_reorient.jpg)

- **Launch**: `revobench visualize --task double_dice_reorient`
- **DTCH**: `D4-T3-C2-H1`
- [Download full task recording · 0:02.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/double_dice_reorient.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Left` (`1`–`6`), `Right` (`1`–`6`) → `Turn`
- **What it does**: Each `Turn` starts independently with both dice showing 1 in upturned palms. The fingers roll each die in hand and correct its tilt using orientation feedback.
- **Good to know**: Choose any of 36 left/right face pairs. The final check requires both target faces to point up while at least two fingertips on each hand remain in contact with its die.

---

<a id="fasten_screw"></a>

### Fasten Screw (`fasten_screw`)

[![Fasten Screw](images/tasks/fasten_screw.jpg)](images/tasks/fasten_screw.jpg)

- **Launch**: `revobench visualize --task fasten_screw`
- **DTCH**: `D3-T3-C1-H2`
- [Download Blender video · 1.5× · 16.47 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/23_fasten_screw__wind_saltflats.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Pick Up` → `Fasten` → `Dock`
- **What it does**: Lifts the electric screwdriver from its stand, aligns it over the screw and presses the trigger switch to drive the screw in, then returns the tool to its stand.
- **Good to know**: Three-step contact-driven PhysX tool-use skill with sequential button unlocking and automatic stand redocking.

---

<a id="fold_glasses"></a>

### Fold Glasses (`fold_glasses`)

[![Fold Glasses](images/tasks/fold_glasses.jpg)](images/tasks/fold_glasses.jpg)

- **Launch**: `revobench visualize --task fold_glasses`
- **DTCH**: `D1-T2-C3-H2`
- [Download Blender video · 1.5× · 33.74 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/10_fold_glasses__cinema.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Fold Temples` → `Lift & Place`
- **What it does**: Uses both index fingers to fold the left and right temples inward, then grasps the folded frame bimanually, lifts it clear of the table, and sets it back down.
- **Good to know**: Two-step PhysX skill with dual-hand per-target tactile tracking (`Both temples` during folding, then `frame` during lifting).

---

<a id="folder_store_pen"></a>

### Folder Store Pen (`folder_store_pen`)

[![Folder Store Pen](images/tasks/folder_store_pen.jpg)](images/tasks/folder_store_pen.jpg)

- **Launch**: `revobench visualize --task folder_store_pen`
- **DTCH**: `D1-T2-C2-H3`
- [Download full task recording · 0:40.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/folder_store_pen.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Lift Pen` → `Open` → `Store Pen` → `Close`
- **What it does**: Picks up the pen with the right hand, opens the hinged folder cover with the left hand, places the pen inside, and closes the cover.
- **Good to know**: Four-step bimanual PhysX coordination skill with dynamic tactile switching across the pen and folder cover.

---

<a id="fridge_drinks"></a>

### Fridge Drinks (`fridge_drinks`)

[![Fridge Drinks](images/tasks/fridge_drinks.jpg)](images/tasks/fridge_drinks.jpg)

- **Launch**: `revobench visualize --task fridge_drinks`
- **DTCH**: `D2-T2-C2-H2`
- [Download full task recording · 0:30.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/fridge_drinks.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Open Door` → `Take Orange` → `Take Lime` → `Close Door`
- **What it does**: Pulls open the tabletop mini-fridge door (~80°) by its vertical handle with the right hand, retrieves the orange and lime bottles sequentially with the left hand and sets both upright on the table, then pushes the handle shut with the right hand.
- **Good to know**: Uses quintic B-spline arm blending to smooth transitions between waypoints (including flowing directly from placing the orange bottle to reaching the lime bottle) while keeping contact-verified grasps, upright settling checks, and passive door hinge physics. Tactile target switches across `door`, `orange`, `lime`, and `door`.

---

<a id="fruit_basket"></a>

### Fruit Basket (`fruit_basket`)

[![Fruit Basket](images/tasks/fruit_basket.jpg)](images/tasks/fruit_basket.jpg)

- **Launch**: `revobench visualize --task fruit_basket`
- **DTCH**: `D1-T1-C2-H1`
- [Download full task recording · 0:10.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/fruit_basket.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Fill Basket`
- **What it does**: Alternates hands continuously to pick five fruits (apple, lemon, lime, tangerine, pear) and release each into the wicker basket—while one hand carries a fruit over the basket, the other reaches for the next.
- **Good to know**: Contact-driven PhysX skill in a fixed layout with five free rigid fruits and a free rigid basket. Checks opposing thumb-and-fingertip contact over the rim and verifies that all five fruits settle inside the upright basket below its rim. The tactile panel tracks each fruit in turn.

---

<a id="hammer"></a>

### Hammer (`hammer`)

[![Hammer](images/tasks/hammer.jpg)](images/tasks/hammer.jpg)

- **Launch**: `revobench visualize --task hammer`
- **DTCH**: `D2-T2-C1-H1`
- [Download Blender video · 1.5× · 13.53 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/22_hammer__tram_depot.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Pick Up Hammer` → `Drive Nail`
- **What it does**: Grips the hammer handle, lifts and aligns the hammer head above the nail, and drives the nail down into the wooden block.
- **Good to know**: Two-step contact-driven PhysX tool manipulation verifying tool pickup before unlocking the striking action.

---

<a id="insert_peg"></a>

### Insert Peg (`insert_peg`)

[![Insert Peg](images/tasks/insert_peg.jpg)](images/tasks/insert_peg.jpg)

- **Launch**: `revobench visualize --task insert_peg`
- **DTCH**: `D1-T2-C1-H1`
- [Download Blender video · 1.5× · 38.81 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/09_insert_peg__aurora_station.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Insert Peg`
- **What it does**: Picks up the square peg from the table, rotates the wrist by 90° to align with the square hole, and slides it smoothly into the socket.
- **Good to know**: Tight-clearance contact-driven PhysX insertion skill requiring rotational alignment before mating.

---

<a id="insert_pen"></a>

### Insert Pen (`insert_pen`)

[![Insert Pen](images/tasks/insert_pen.jpg)](images/tasks/insert_pen.jpg)

- **Launch**: `revobench visualize --task insert_pen`
- **DTCH**: `D1-T1-C1-H1`
- [Download Blender video · 1.5× · 19.51 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/19_insert_pen__textile_mill.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Insert Pen`
- **What it does**: Grasps a pen lying on the desk, reorients it upright, and drops it cleanly into the pen holder.
- **Good to know**: Single-step contact-driven PhysX pick-reorient-insert skill with real cup support after release.

---

<a id="insert_pipette"></a>

### Insert Pipette (`insert_pipette`)

[![Insert Pipette](images/tasks/insert_pipette.jpg)](images/tasks/insert_pipette.jpg)

- **Launch**: `revobench visualize --task insert_pipette`
- **DTCH**: `D2-T2-C1-H1`
- [Download full task recording · 0:17.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/insert_pipette.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Insert Pipette`
- **What it does**: Lifts the laboratory pipette from its cradle, rotates it upright, and inserts its tip into the glass vessel while maintaining a steady grip.
- **Good to know**: Precision PhysX contact skill verifying vertical alignment and clear entry into the vessel neck.

---

<a id="install_dimm_power_on"></a>

### Install DIMM Power On (`install_dimm_power_on`)

[![Install DIMM Power On](images/tasks/install_dimm_power_on.jpg)](images/tasks/install_dimm_power_on.jpg)

- **Launch**: `revobench visualize --task install_dimm_power_on`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 0:21.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/install_dimm_power_on.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Install DIMM` → `Power On`
- **What it does**: Default startup scene: seats a memory module into the motherboard DIMM slot with both hands, then presses the chassis power button with the right index finger to turn on the LEDs and fans.
- **Good to know**: Two-step PhysX skill checking secure DIMM seating before enabling **Power On**; tactile target switches from `dimm` to `power_cap`.

---

<a id="kitchen"></a>

### Kitchen (`kitchen`)

[![Kitchen](images/tasks/kitchen.jpg)](images/tasks/kitchen.jpg)

- **Launch**: `revobench visualize --task kitchen`
- **DTCH**: `D1-T1-C1-H1`
- [Download full task recording · 0:48.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/kitchen.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Move Potato` → `Move Meat 1` → `Move Meat 2`
- **What it does**: Transfers one potato chunk and two meat chunks sequentially from the skillet into the serving bowl.
- **Good to know**: Three-step contact-driven PhysX transfer skill with automatic tactile tracking across `potato_chunk_0`, `meat_chunk_1`, and `meat_chunk_0`.

---

<a id="lift_bucket"></a>

### Lift Bucket (`lift_bucket`)

[![Lift Bucket](images/tasks/lift_bucket.jpg)](images/tasks/lift_bucket.jpg)

- **Launch**: `revobench visualize --task lift_bucket`
- **DTCH**: `D1-T2-C1-H2`
- [Download full task recording · 0:24.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/lift_bucket.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Carry Bucket`
- **What it does**: Raises the hinged wire handle of the bucket, lifts and carries the bucket across the table, and sets it down upright before releasing.
- **Good to know**: Contact-driven PhysX skill on an articulated bail handle requiring stable upright placement after release.

---

<a id="lift_carton"></a>

### Lift Carton (`lift_carton`)

[![Lift Carton](images/tasks/lift_carton.jpg)](images/tasks/lift_carton.jpg)

- **Launch**: `revobench visualize --task lift_carton`
- **DTCH**: `D1-T3-C3-H1`
- [Download Blender video · 1.5× · 7.40 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/01_lift_carton__warehouse.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Refresh Target`, `Move Carton`
- **What it does**: Hugs and lifts the cardboard carton bimanually and places it at the highlighted target pose; click **Refresh Target** anytime before moving to randomize the target position and yaw.
- **Good to know**: Supports randomized target pose generation inside the reachable workspace and verifies stable bimanual transport and placement.

---

<a id="lift_kettle_lid"></a>

### Lift Kettle Lid (`lift_kettle_lid`)

[![Lift Kettle Lid](images/tasks/lift_kettle_lid.jpg)](images/tasks/lift_kettle_lid.jpg)

- **Launch**: `revobench visualize --task lift_kettle_lid`
- **DTCH**: `D1-T2-C1-H1`
- [Download Blender video · 1.5× · 14.27 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/08_lift_kettle_lid__bamboo_garden.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Lift Lid` → `Lower Lid`
- **What it does**: Pinches the kettle lid knob with the right thumb and index finger, lifts the lid cleanly off the kettle, then lowers it back and releases.
- **Good to know**: Two-step PhysX pinch skill verifying continuous two-finger contact force during lift and clean seating on return.

---

<a id="lift_pot_lid"></a>

### Lift Pot Lid (`lift_pot_lid`)

[![Lift Pot Lid](images/tasks/lift_pot_lid.jpg)](images/tasks/lift_pot_lid.jpg)

- **Launch**: `revobench visualize --task lift_pot_lid`
- **DTCH**: `D2-T2-C1-H2`
- [Download full task recording · 0:27.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/lift_pot_lid.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Lift Lid` → `Lower Lid`
- **What it does**: `Lift Lid` uses three fingers of the right hand to lift the free lid off the pot and set it on the table. `Lower Lid` regrasps the handle from the table and seats the lid level on the rim.
- **Good to know**: Each step ends only when the lid rests level on the intended surface with the hand clear. The pot must stay in place throughout.

---

<a id="make_burger"></a>

### Make Burger (`make_burger`)

[![Make Burger](images/tasks/make_burger.jpg)](images/tasks/make_burger.jpg)

- **Launch**: `revobench visualize --task make_burger`
- **DTCH**: `D1-T1-C2-H2`
- [Download full task recording · 0:20.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/make_burger.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top`
- **What it does**: Assembles a six-layer burger from individual ingredient plates onto the center plate: bottom bun, patty, cheese slice, tomato, lettuce, and sesame top bun. Choose **Run All** for overlapped bimanual assembly (one hand reaches for the next dish while the other stacks) or step layer by layer with **Finish All** to resume.
- **Good to know**: Uses quintic B-spline arm trajectories and overlapped bimanual scheduling (~19.0 s full six-layer build in simulation, zero self-collisions). Every layer is an independent PhysX rigid body with verified inter-layer support and automatic tactile target switching across all six ingredients.

---

<a id="marker_capping"></a>

### Marker Capping (`marker_capping`)

[![Marker Capping](images/tasks/marker_capping.jpg)](images/tasks/marker_capping.jpg)

- **Launch**: `revobench visualize --task marker_capping`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 0:27.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/marker_capping.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Cap & Store`
- **What it does**: Pinches the uncapped marker with the left hand and the red cap with the right hand, turns both upright to align tip and cap, seats the cap, releases the right hand, and places the capped marker tail-first into the pen cup.
- **Good to know**: Contact-driven PhysX skill in a fixed layout with three independent rigid bodies (marker, hollow cap, cup). Verifies cap seating against the barrel shoulder, retention during transfer, and stable cup support after withdrawal; tactile panel tracks the marker.

---

<a id="open_book"></a>

### Open Book (`open_book`)

[![Open Book](images/tasks/open_book.jpg)](images/tasks/open_book.jpg)

- **Launch**: `revobench visualize --task open_book`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 0:22.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/open_book.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Take Book` → `Set Down` → `Open`
- **What it does**: Pulls a hardback book out of an 8°-angled desk shelf with both hands, sets it flat in front of the robot, then braces the spine with the left hand while the right hand opens the cover flat to 180°.
- **Good to know**: Three-step PhysX skill with a passive spine hinge (no individual page turning). Verifies shelf extraction, tabletop support on both halves after opening, and automatic tactile switching (`book` → `cover`).

---

<a id="open_fridge"></a>

### Open Fridge (`open_fridge`)

[![Open Fridge](images/tasks/open_fridge.jpg)](images/tasks/open_fridge.jpg)

- **Launch**: `revobench visualize --task open_fridge`
- **DTCH**: `D2-T2-C1-H1`
- [Download full task recording · 0:07.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/open_fridge.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Open Fridge`
- **What it does**: RevoTron faces a freestanding fridge-freezer; the right fingertips hook behind the vertical handle and sweep along an arc to open the upper refrigerator door roughly 60° while the lower freezer stays shut.
- **Good to know**: Contact-driven PhysX skill on a passively damped door hinge. Checks multi-finger contact on the handle during the pull and verifies that the door remains settled at ≥ 50° open after withdrawal. **Reset** closes the door.

---

<a id="open_stapler"></a>

### Open Stapler (`open_stapler`)

[![Open Stapler](images/tasks/open_stapler.jpg)](images/tasks/open_stapler.jpg)

- **Launch**: `revobench visualize --task open_stapler`
- **DTCH**: `D1-T2-C1-H1`
- [Download Blender video · 1.5× · 15.47 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/21_open_stapler__station.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Open` → `Close`
- **What it does**: Pinches and lifts the hinged top arm of the desk stapler open with the right hand, then lowers it back closed and releases.
- **Good to know**: Two-step PhysX hinged-mechanism skill checking sustained pinch contact during opening and full closure on return.

---

<a id="pen_spin"></a>

### Pen Spin (`pen_spin`)

[![Pen Spin](images/tasks/pen_spin.jpg)](images/tasks/pen_spin.jpg)

- **Launch**: `revobench visualize --task pen_spin`
- **DTCH**: `D4-T3-C1-H1`
- [Download Blender video · 1.5× · 10.00 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/06_pen_spin__classroom.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Grasp & Start`, `Forward`, `Reverse`, `Stop`
- **What it does**: Grasps the pen in the right hand and starts continuous in-hand pen spinning; switch between **Forward**, **Reverse**, and **Stop** interactively to change spin direction or brake and hold.
- **Good to know**: Driven by a bundled ONNX RL policy (`policy_v40.onnx`) running in real time with full fingertip and palm tactile visualization.

---

<a id="plug_charger"></a>

### Plug Charger (`plug_charger`)

[![Plug Charger](images/tasks/plug_charger.jpg)](images/tasks/plug_charger.jpg)

- **Launch**: `revobench visualize --task plug_charger`
- **DTCH**: `D1-T2-C1-H1`
- [Download full task recording · 0:23.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/plug_charger.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Plug In`
- **What it does**: Grasps the charger plug with the left hand, aligns the prongs with the wall/block socket, inserts it fully, and releases.
- **Good to know**: Single-step contact-driven PhysX insertion skill requiring fine alignment and axial insertion force.

---

<a id="power_drill"></a>

### Power Drill (`power_drill`)

[![Power Drill](images/tasks/power_drill.jpg)](images/tasks/power_drill.jpg)

- **Launch**: `revobench visualize --task power_drill`
- **DTCH**: `D2-T2-C1-H2`
- [Download Blender video · 1.5× · 31.04 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/03_power_drill__letterpress.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Pick Up Drill` → `Align` → `Put Back`
- **What it does**: Picks up the cordless power drill from the table, aligns the drill bit downward above the target board, then returns the drill upright to the table and releases it.
- **Good to know**: Three-step PhysX tool-handling skill checking stable grip transfer and upright return.

---

<a id="precision_weighing"></a>

### Precision Weighing (`precision_weighing`)

[![Precision Weighing](images/tasks/precision_weighing.jpg)](images/tasks/precision_weighing.jpg)

- **Launch**: `revobench visualize --task precision_weighing`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 0:15.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/precision_weighing.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Target (g)` (`1`–`100`, default `50`) → `Execute`
- **What it does**: Tares the scale and uses the left index finger to push an 8-bead (8 g) gold coarse scoop and the right index finger to operate a 1-bead (1 g) turquoise fine scoop until reaching the requested target weight.
- **Good to know**: Closed-loop PhysX weighing: after each scoop the controller waits for the scale reading to settle before selecting coarse vs. fine dispensing. Display filters impact spikes; final verification requires 0.5 s raw load stability within 0.25 g of target and exact bead count in the pan (stalls, spills, or overload trigger an error).

---

<a id="proposal_05_erase_board"></a>

### Erase Board (`proposal_05_erase_board`)

[![Erase Board](images/tasks/proposal_05_erase_board.jpg)](images/tasks/proposal_05_erase_board.jpg)

- **Launch**: `revobench visualize --task proposal_05_erase_board`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:28.9](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_05_erase_board.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Erase board`
- **What it does**: The left hand braces the top frame of a tabletop mini chalkboard while the right hand picks up the felt eraser, wipes across the slate with the black felt face pressed flat against the board, and sets the eraser down.
- **Good to know**: The felt must stay within 15° of the slate, and its contact footprint must cover at least 90% of the target area. The 480 Hz PhysX checks also track contact loads and the left-hand brace. The RevoSim MT target is `Chalkboard + eraser`.

---

<a id="proposal_07_turn_bread"></a>

### Turn Bread (`proposal_07_turn_bread`)

[![Turn Bread](images/tasks/proposal_07_turn_bread.jpg)](images/tasks/proposal_07_turn_bread.jpg)

- **Launch**: `revobench visualize --task proposal_07_turn_bread`
- **DTCH**: `D2-T3-C4-H2`
- [Download full task recording · 0:34.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_07_turn_bread.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Turn bread`
- **What it does**: Both hands pick up a four-tine fork and a flat spatula in overhand grips, slide the spatula under a slice of toast while bracing the crust with the fork, flip the toast 180° onto its other side, cushion its landing with the fork, center it on the plate, and return both utensils to the table.
- **Good to know**: Native PhysX (480 Hz) bimanual tool-coordination skill with free rigid bodies and differentiated handle/steel friction; verifies full 180° turn inside the plate rim, continuous upward support, natural dorsal-up grips, zero hand-toast contact, and 10-finger RevoSim MT feedback (`Fork + spatula`).

---

<a id="proposal_16_extract_brushpen"></a>

### Extract Brushpen (`proposal_16_extract_brushpen`)

[![Extract Brushpen](images/tasks/proposal_16_extract_brushpen.jpg)](images/tasks/proposal_16_extract_brushpen.jpg)

- **Launch**: `revobench visualize --task proposal_16_extract_brushpen`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:11.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_16_extract_brushpen.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Extract brushpen`
- **What it does**: The left hand steadies a hardcover book resting on the shaft of a calligraphy brushpen while the right hand grasps the exposed bamboo barrel, draws the brushpen smoothly along its axis without disturbing the book or pressing the bristles, and sets it down clear of the cover.
- **Good to know**: Native PhysX (480 Hz) bimanual skill with differentiated shaft/grip friction; verifies real initial book load, zero bristle contact, bounded book slip (≤20 mm) and lift (≤30 mm), final separation ≥20 mm, dorsal-up hand posture, and simultaneous bimanual RevoSim MT feedback (`Book + brushpen`).

---

<a id="proposal_24_pack_tetris"></a>

### Pack Tetris (`proposal_24_pack_tetris`)

[![Pack Tetris](images/tasks/proposal_24_pack_tetris.jpg)](images/tasks/proposal_24_pack_tetris.jpg)

- **Launch**: `revobench visualize --task proposal_24_pack_tetris`
- **DTCH**: `D2-T2-C2-H2`
- [Download full task recording · 0:34.7](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_24_pack_tetris.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Pack pieces`
- **What it does**: Both hands take turns lifting four wooden polyomino blocks (Z, T, L, I) by their chamfered sidewalls, rotating each piece in midair to match its marked outline in the walnut tray, and releasing them cleanly without mutual collisions.
- **Good to know**: Native PhysX (480 Hz) bimanual packing skill with zero top handles; verifies real midair lift and rotation for every piece, sub-millimeter final placement (≤3 mm, ≤5°), full 2 s released tray stability, natural overhand posture, and 5-finger RevoSim MT feedback (`T + I  /  Z + L`).

---

<a id="proposal_27_reindex_tubes"></a>

### Reindex Tubes (`proposal_27_reindex_tubes`)

[![Reindex Tubes](images/tasks/proposal_27_reindex_tubes.jpg)](images/tasks/proposal_27_reindex_tubes.jpg)

- **Launch**: `revobench visualize --task proposal_27_reindex_tubes`
- **DTCH**: `D1-T2-C1-H3`
- [Download full task recording · 0:27.3](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_27_reindex_tubes.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Swap tubes`
- **What it does**: Using the empty fourth bore of a walnut laboratory rack as a buffer, the right hand exchanges the red and blue graduated glass sample tubes in three vertical extract-transfer-insert steps while leaving the middle amber witness tube untouched.
- **Good to know**: Native PhysX (480 Hz) precision insertion skill with differentiated upper-barrel grip and lower-bore slide friction; verifies full vertical clearance before lateral motion, high over-tube transfer clearance, minimal rack/witness drift, upright seating (≤10°), and 3-finger RevoSim MT feedback (`Sample tubes`).

---

<a id="proposal_28_extract_l_piece"></a>

### Extract L Piece (`proposal_28_extract_l_piece`)

[![Extract L Piece](images/tasks/proposal_28_extract_l_piece.jpg)](images/tasks/proposal_28_extract_l_piece.jpg)

- **Launch**: `revobench visualize --task proposal_28_extract_l_piece`
- **DTCH**: `D2-T1-C1-H1`
- [Download full task recording · 0:16.8](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_28_extract_l_piece.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Turn through gap`
- **What it does**: The right hand grasps a chamfered wooden L-shaped block from above, feeds its long arm at low height into the narrow throat formed by a hardcover book and a tea tin, rotates smoothly in the gap to clear the trailing foot without passing over the obstacles, and places it flat in the target zone.
- **Good to know**: Native PhysX (480 Hz) constrained-passage skill using scanned book and tea-tin meshes; verifies that the real mesh throat blocks straight pushes, low clearance (≤30 mm and below the book top), >30° in-gap rotation, zero obstacle collision, bounded obstacle shift (≤10 mm), and 5-finger RevoSim MT feedback (`L piece`).

---

<a id="proposal_31_bottom_book"></a>

### Extract Bottom Book (`proposal_31_bottom_book`)

[![Extract Bottom Book](images/tasks/proposal_31_bottom_book.jpg)](images/tasks/proposal_31_bottom_book.jpg)

- **Launch**: `revobench visualize --task proposal_31_bottom_book`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:15.1](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_31_bottom_book.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Unload and pull`
- **What it does**: The left hand grips the opposing edges of a hardcover notebook carrying a free vintage alarm clock and lifts them slightly off the bottom book, while the right hand presses the exposed book cover to slide it completely clear before the left hand gently sets the notebook-and-clock stack onto the desk.
- **Good to know**: Native PhysX (480 Hz) three-body stack skill with real scanned book, notebook, and alarm clock; verifies zero robot-clock contact, bounded clock relative shift (≤20 mm) and tilt (≤15°), clean horizontal extraction and 2 s hands-free rest, plus 4-finger dual-hand RevoSim MT feedback (`Notebook + book`).

---

<a id="proposal_38_two_bottles_one_grasp"></a>

### Two Bottles One Grasp (`proposal_38_two_bottles_one_grasp`)

[![Two Bottles One Grasp](images/tasks/proposal_38_two_bottles_one_grasp.jpg)](images/tasks/proposal_38_two_bottles_one_grasp.jpg)

- **Launch**: `revobench visualize --task proposal_38_two_bottles_one_grasp`
- **DTCH**: `D3-T2-C1-H1`
- [Download full task recording · 0:15.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_38_two_bottles_one_grasp.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Move both bottles`
- **What it does**: Using the right hand alone, the thumb opposes the middle and ring fingers across a scanned perfume bottle and hydrating-oil bottle simultaneously, lifting both upright in a single grasp, transporting them across the table, and setting both upright inside the concave ceramic plate well.
- **Good to know**: Native PhysX (480 Hz) single-hand multi-object grasp with zero left-hand contact; verifies continuous inter-bottle compression, ≥30 mm shared lift and ≥200 mm transport, upright independent plate-base support for 2 s, natural overhead posture, and simultaneous 3-finger RevoSim MT feedback (`Perfume + oil`).

---

<a id="proposal_40_hat_brim"></a>

### Hat Brim Handover (`proposal_40_hat_brim`)

[![Hat Brim Handover](images/tasks/proposal_40_hat_brim.jpg)](images/tasks/proposal_40_hat_brim.jpg)

- **Launch**: `revobench visualize --task proposal_40_hat_brim`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:13.7](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_40_hat_brim.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Regrip and turn`
- **What it does**: The left hand pinches both faces of a side-lying baseball cap's visor brim and lifts it clear of the desk, hands it off in midair to the right hand gripping the exterior crown, and the right hand alone rotates the cap upright with the visor facing forward and sets it down beside the untouched notebook.
- **Good to know**: Native PhysX (480 Hz) airborne bimanual handover using scanned baseball cap and notebook meshes; verifies visor-first pickup, ≥0.2 s midair bimanual overlap, right-hand-only reorientation to within 15° of upright and forward heading, zero notebook contact, and synchronized dual-hand RevoSim MT feedback (`Baseball cap`).

---

<a id="proposal_43_roll_and_catch"></a>

### Roll and Catch (`proposal_43_roll_and_catch`)

[![Roll and Catch](images/tasks/proposal_43_roll_and_catch.jpg)](images/tasks/proposal_43_roll_and_catch.jpg)

- **Launch**: `revobench visualize --task proposal_43_roll_and_catch`
- **DTCH**: `D2-T2-C3-H2`
- [Download full task recording · 0:18.2](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_43_roll_and_catch.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Roll and catch`
- **What it does**: The right hand pushes a baseball so it rolls across the table past the tissue box. The open left hand stops the ball, grasps it once it is still, lifts it and sets it gently back on the table.
- **Good to know**: The ball must roll freely for at least 150 mm between hands and travel no more than 50 mm beyond the receiving zone. The 480 Hz PhysX checks also track slip, the stop before pickup and any contact with the tissue box. The RevoSim MT target is `Baseball`.

---

<a id="proposal_50_stamp_notebook"></a>

### Stamp Notebook (`proposal_50_stamp_notebook`)

[![Stamp Notebook](images/tasks/proposal_50_stamp_notebook.jpg)](images/tasks/proposal_50_stamp_notebook.jpg)

- **Launch**: `revobench visualize --task proposal_50_stamp_notebook`
- **DTCH**: `D2-T2-C1-H2`
- [Download full task recording · 0:19.1](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_50_stamp_notebook.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Stamp notebook`
- **What it does**: The right hand grasps the wooden handle of a scanned stamp, aligns the die vertically over two target frames printed on a hardcover notebook cover, presses and holds each impression cleanly with full mid-air separation between targets, and sets the stamp upright back on the desk.
- **Good to know**: Native PhysX (480 Hz) precision vertical stamping skill using scanned seal and notebook assets; verifies two distinct contact events (0.3–0.8 s dwell, ≤5 mm center error, ≤10° yaw error, ≤2 mm sole slip bound), notebook drift ≤10 mm, 2 s free rest, and 3-finger RevoSim MT feedback (`Stamp handle`).

---

<a id="proposal_52_two_tools_apple"></a>

### Two Tools Apple (`proposal_52_two_tools_apple`)

[![Two Tools Apple](images/tasks/proposal_52_two_tools_apple.jpg)](images/tasks/proposal_52_two_tools_apple.jpg)

- **Launch**: `revobench visualize --task proposal_52_two_tools_apple`
- **DTCH**: `D2-T3-C4-H2`
- [Download full task recording · 0:25.6](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_52_two_tools_apple.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Transfer apple`
- **What it does**: The left hand holds a serving spoon and the right hand holds a spatula to cradle a scanned red apple from underneath and the side, lifting it ≥30 mm and transferring it ≥150 mm into a concave ceramic plate without ever touching the apple with the hands before returning both utensils to the desk.
- **Good to know**: Native PhysX (480 Hz) bimanual tool-collaboration skill with scanned apple and concave plate; verifies continuous dual-tool support throughout elevated transfer, zero robot-apple contact, 2 s settled rest inside the plate well, natural overhead posture, and synchronized dual-hand RevoSim MT feedback (`Spoon + spatula`).

---

<a id="proposal_55_roller_sponge"></a>

### Roller Sponge (`proposal_55_roller_sponge`)

[![Roller Sponge](images/tasks/proposal_55_roller_sponge.jpg)](images/tasks/proposal_55_roller_sponge.jpg)

- **Launch**: `revobench visualize --task proposal_55_roller_sponge`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:20.2](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_55_roller_sponge.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Roll over sponge`
- **What it does**: Both hands grasp opposite ends of a solid hardwood rolling pin, position its cylindrical barrel onto a scanned kitchen sponge, roll it smoothly forward and back across ≥80% of the sponge length while rotating about its own long axis, and return it to the tabletop.
- **Good to know**: Native PhysX (480 Hz) bimanual pure-rolling skill with a single free rigid-body rolling pin (no hidden axle); verifies ≥80% forward and return contact coverage, true axial rolling-to-travel ratio ≈1.0 (forbidding pure sliding), sponge shift ≤20 mm, rigid penetration ≤0.5 mm, and 10-finger RevoSim MT feedback (`Rolling pin`).

---

<a id="proposal_58_wipe_plate_faces"></a>

### Wipe Plate Faces (`proposal_58_wipe_plate_faces`)

[![Wipe Plate Faces](images/tasks/proposal_58_wipe_plate_faces.jpg)](images/tasks/proposal_58_wipe_plate_faces.jpg)

- **Launch**: `revobench visualize --task proposal_58_wipe_plate_faces`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:38.2](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_58_wipe_plate_faces.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Wipe both faces`
- **What it does**: The left hand directly pinches the rim of a scanned ceramic plate with no auxiliary handle while the right hand holds a scanned kitchen sponge to scrub three zones on the inner face, then tilts and flips the suspended plate in midair to wipe three zones on the outer bottom face before setting both upright on the desk.
- **Good to know**: Native PhysX (480 Hz) handleless bimanual dish-washing skill; verifies continuous fingertip rim support across all airborne substeps, zero table strikes, 6/6 back-and-forth loaded wipe zones across inner and outer faces, 2 s upright hands-free rest, and dual-hand RevoSim MT feedback (`Plate and sponge`).

---

<a id="proposal_63_ball_plate_level"></a>

### Ball Plate Level (`proposal_63_ball_plate_level`)

[![Ball Plate Level](images/tasks/proposal_63_ball_plate_level.jpg)](images/tasks/proposal_63_ball_plate_level.jpg)

- **Launch**: `revobench visualize --task proposal_63_ball_plate_level`
- **DTCH**: `D2-T3-C4-H1`
- [Download full task recording · 0:17.2](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_63_ball_plate_level.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Carry the plate`
- **What it does**: Both hands grip opposite edges of a ceramic plate and carry it level to a spot beside the coaster. The golf ball is free to roll, and neither hand may touch it.
- **Good to know**: The plate must clear the table by at least 40 mm during a horizontal carry of at least 200 mm. The ball’s horizontal offset from the plate center must not exceed 50% of the effective radius. The 480 Hz PhysX checks include a two-second rest after set-down. The RevoSim MT target is `Plate rim`.

---

<a id="proposal_65_book_ramp_ball"></a>

### Book Ramp Ball (`proposal_65_book_ramp_ball`)

[![Book Ramp Ball](images/tasks/proposal_65_book_ramp_ball.jpg)](images/tasks/proposal_65_book_ramp_ball.jpg)

- **Launch**: `revobench visualize --task proposal_65_book_ramp_ball`
- **DTCH**: `D2-T2-C2-H2`
- [Download full task recording · 0:20.9](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_65_book_ramp_ball.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Build ramp and roll`
- **What it does**: The left hand lifts a scanned hardcover book and props one edge onto a soup can to form a freestanding inclined ramp facing a tray, then the right hand places and releases a free golf ball at the upper edge so gravity rolls it down the ramp into the tray.
- **Good to know**: Native PhysX (480 Hz) tool-construction and gravity-rolling skill with four scanned objects; verifies freestanding ramp stability without hand support, hands-free gravity rolling down the incline into the tray well, 2 s post-release rest, natural hand posture, and synchronized RevoSim MT feedback (`Book + golf ball`).

---

<a id="proposal_71_meter_dice_cup"></a>

### Meter Dice Cup (`proposal_71_meter_dice_cup`)

[![Meter Dice Cup](images/tasks/proposal_71_meter_dice_cup.jpg)](images/tasks/proposal_71_meter_dice_cup.jpg)

- **Launch**: `revobench visualize --task proposal_71_meter_dice_cup`
- **DTCH**: `D2-T3-C2-H2`
- [Download full task recording · 0:43.5](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_71_meter_dice_cup.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Pour one at a time`
- **What it does**: The right hand loads three scanned dice one by one into a hollow measuring cup, then the left hand lifts the loaded cup over a red plate and meters out the three dice one at a time via controlled tilt-and-recovery cycles before setting the cup upright back on the desk.
- **Good to know**: Native PhysX (480 Hz) bimanual loading and single-item pouring skill with real hollow cup scans; verifies sequential loading, single-die rim exits separated by ≥0.3 s with sustained cup-and-wrist tilt recovery pauses, zero finger entry into the cup bore, 2 s upright rest, and RevoSim MT feedback (`Cup + dice`).

---

<a id="proposal_72_cup_to_cup_ball"></a>

### Cup to Cup Ball (`proposal_72_cup_to_cup_ball`)

[![Cup to Cup Ball](images/tasks/proposal_72_cup_to_cup_ball.jpg)](images/tasks/proposal_72_cup_to_cup_ball.jpg)

- **Launch**: `revobench visualize --task proposal_72_cup_to_cup_ball`
- **DTCH**: `D2-T2-C3-H2`
- [Download full task recording · 0:18.1](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_72_cup_to_cup_ball.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Pour golf ball`
- **What it does**: Both hands directly grasp the outer walls of two real hollow cups—a blue source cup containing a free golf ball and an empty orange receiver cup—lift both clear of the desk, bring the rims close together, pour the ball cleanly from the blue cup into the orange cup, and set both upright back down.
- **Good to know**: Native PhysX (480 Hz) handleless bimanual aerial pouring skill; verifies zero ball-robot, ball-table, and cup-cup contacts, rim-to-rim transfer gap <30 mm, continuous dual-cup elevation and rolling exit, 2 s settled rest with the ball on the orange cup floor, and simultaneous dual-hand RevoSim MT feedback (`Blue + orange cups`).

---

<a id="proposal_75_can_pyramid"></a>

### Can Pyramid (`proposal_75_can_pyramid`)

[![Can Pyramid](images/tasks/proposal_75_can_pyramid.jpg)](images/tasks/proposal_75_can_pyramid.jpg)

- **Launch**: `revobench visualize --task proposal_75_can_pyramid`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 0:24.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_75_can_pyramid.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Stack cans`
- **What it does**: Places two scanned soup cans side by side horizontally on the desk as a base row, then lifts and seats the third horizontal can into the saddle formed between them to build a freestanding 2+1 pyramid.
- **Good to know**: Native PhysX (480 Hz) free-cylinder stacking skill on the flat desk with zero stoppers or grooves; verifies simultaneous upward load from both base cans, zero upper-can desk contact, axial alignment within <10°, 3.0 s freestanding post-release hold, and synchronized RevoSim MT feedback (`Soup cans`).

---

<a id="proposal_76_utensil_safe_handover"></a>

### Utensil Safe Handover (`proposal_76_utensil_safe_handover`)

[![Utensil Safe Handover](images/tasks/proposal_76_utensil_safe_handover.jpg)](images/tasks/proposal_76_utensil_safe_handover.jpg)

- **Launch**: `revobench visualize --task proposal_76_utensil_safe_handover`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:17.8](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_76_utensil_safe_handover.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Hand over knife safely`
- **What it does**: The right hand lifts a rosewood-handled knife strictly by its handle and offers the handle end to the left hand; the left hand establishes a firm opposing grip on the handle before the right hand releases, then places the knife safely inside a scanned tray with the tip pointing inward.
- **Good to know**: Native PhysX (480 Hz) safety-critical bimanual handover skill; verifies zero blade or tip contact across all 66 robot links, continuous mid-air dual-hand handle overlap (~0.95 s), blade-inward tray seating with 2 s hands-free rest, natural posture, and simultaneous dual-hand RevoSim MT feedback (`Knife handle`).

---

<a id="proposal_91_loaded_skillet_support"></a>

### Loaded Skillet Support (`proposal_91_loaded_skillet_support`)

[![Loaded Skillet Support](images/tasks/proposal_91_loaded_skillet_support.jpg)](images/tasks/proposal_91_loaded_skillet_support.jpg)

- **Launch**: `revobench visualize --task proposal_91_loaded_skillet_support`
- **DTCH**: `D2-T3-C3-H1`
- [Download full task recording · 0:16.8](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_91_loaded_skillet_support.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Move loaded skillet`
- **What it does**: The right hand grips the handle while the left supports the lower outside of the skillet. Together they carry the skillet and its loose lemon to a stone coaster and release only after the coaster takes the load.
- **Good to know**: Both hands must support the skillet during a horizontal carry of at least 200 mm. Maximum tilt is 3°. The lemon must stay within the central half-radius of the skillet without touching the robot or table. PhysX runs at 480 Hz and checks for two seconds of rest. The RevoSim MT target is `Skillet`.

---

<a id="pull_jenga_block"></a>

### Pull Jenga Block (`pull_jenga_block`)

[![Pull Jenga Block](images/tasks/pull_jenga_block.jpg)](images/tasks/pull_jenga_block.jpg)

- **Launch**: `revobench visualize --task pull_jenga_block`
- **DTCH**: `D1-T3-C3-H3`
- [Download Blender video · 1.5× · 17.88 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/05_pull_jenga_block__home.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Probe` → `Extract` → `Stack`
- **What it does**: Probes blocks in the Jenga tower with the right index finger to push out a loose block, extracts it with the left hand, and stands it on top of the tower.
- **Good to know**: Three-step bimanual contact-driven PhysX skill exercising delicate probing without toppling the tower.

---

<a id="rotate_knob"></a>

### Rotate Knob (`rotate_knob`)

[![Rotate Knob](images/tasks/rotate_knob.jpg)](images/tasks/rotate_knob.jpg)

- **Launch**: `revobench visualize --task rotate_knob`
- **DTCH**: `D2-T3-C1-H1`
- [Download full task recording · 0:13.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/rotate_knob.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Turn Knob`
- **What it does**: Grips the rotary control knob, twists it to the target angle, and releases so the internal spring returns it to zero.
- **Good to know**: Single-step PhysX contact skill on a spring-loaded rotary joint checking both twist angle and spring return.

---

<a id="slide_utility_knife"></a>

### Slide Utility Knife (`slide_utility_knife`)

[![Slide Utility Knife](images/tasks/slide_utility_knife.jpg)](images/tasks/slide_utility_knife.jpg)

- **Launch**: `revobench visualize --task slide_utility_knife`
- **DTCH**: `D3-T2-C3-H1`
- [Download full task recording · 0:11.4](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/slide_utility_knife.mp4) · [All 25 tabletop tasks](TASK_VIDEOS.md#tabletop-skills)
- **Skills**: `Extend and Retract`
- **What it does**: The left hand steadies the utility knife on the table while the right thumb pushes the slider to extend the blade, then pulls it back to retract it.
- **Good to know**: The blade must reach at least 80% of the 80 mm rail travel and return to at most 10% extension. The 480 Hz PhysX checks require the right thumb pad to maintain contact with the slider throughout the stroke. The RevoSim MT target is `Grip + slider`.

---

<a id="solve_burr_puzzle"></a>

### Solve Burr Puzzle (`solve_burr_puzzle`)

[![Solve Burr Puzzle](images/tasks/solve_burr_puzzle.jpg)](images/tasks/solve_burr_puzzle.jpg)

- **Launch**: `revobench visualize --task solve_burr_puzzle`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:51.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/solve_burr_puzzle.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Brace` → `Pull Key` → `Park Key` → `Lift Post`
- **What it does**: Removes the two interlocking pieces from a six-piece burr puzzle. The robot slides the horizontal key bar into the long tray slot, then lifts the vertical locking post into the square tray socket.
- **Good to know**: The task ends with both locking pieces in their own tray slots. The other four bars must stay assembled as a stable core throughout the extraction.

---

<a id="sop_lab_pipetting"></a>

### SOP Lab Pipetting (`sop_lab_pipetting`)

[![SOP Lab Pipetting](images/tasks/sop_lab_pipetting.jpg)](images/tasks/sop_lab_pipetting.jpg)

- **Launch**: `revobench visualize --task sop_lab_pipetting`
- **DTCH**: `D3-T2-C1-H2`
- [Download full task recording · 0:31.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/sop_lab_pipetting.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pick Up` → `Press` → `Dock`
- **What it does**: After pickup, `Press` cycles the plunger twice, first at the reagent vial mouth and then about 6 mm above the capped sample tube. `Dock` returns the micropipette upright to its stand and releases it.
- **Good to know**: Both dry cycles require a thumb press and full spring return without touching the labware. No liquid is simulated. The tool must remain still in the stand with the hand clear.

---

<a id="stack_blocks"></a>

### Stack Blocks (`stack_blocks`)

[![Stack Blocks](images/tasks/stack_blocks.jpg)](images/tasks/stack_blocks.jpg)

- **Launch**: `revobench visualize --task stack_blocks`
- **DTCH**: `D1-T2-C1-H2`
- [Download Blender video · 1.5× · 19.62 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/18_stack_blocks__coast.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Stack Cube` → `Add Cylinder`
- **What it does**: Picks and places the cube onto the base block, then stacks the cylinder cleanly on top of the cube.
- **Good to know**: Two-step PhysX stacking skill with sequential unlocking and tactile target switching (`object_1_primitive_cube` → `object_2_primitive_cylinder`).

---

<a id="swap_dslr_lens"></a>

### Swap DSLR Lens (`swap_dslr_lens`)

[![Swap DSLR Lens](images/tasks/swap_dslr_lens.jpg)](images/tasks/swap_dslr_lens.jpg)

- **Launch**: `revobench visualize --task swap_dslr_lens`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:38.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/swap_dslr_lens.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Remove 50mm` → `Mount 85mm`
- **What it does**: Braces the DSLR body with the left hand while the right hand twists off the 50 mm lens and parks it in its cradle, then picks up, aligns, and locks the 85 mm lens onto the bayonet mount.
- **Good to know**: Two-step bimanual PhysX bayonet-mount skill with dual-target tactile tracking (`Camera + 50mm` → `Camera + 85mm`).

---

<a id="type_text"></a>

### Type Text (`type_text`)

[![Type Text](images/tasks/type_text.jpg)](images/tasks/type_text.jpg)

- **Launch**: `revobench visualize --task type_text`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 0:15.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/type_text.mp4) · [27 viewer tasks](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Text field` → `Type`
- **What it does**: Types any custom text entered in the input box using both hands on the physical desk keyboard; each physical keystroke appears live on the simulated monitor.
- **Good to know**: Interactive parameterized PhysX keyboard skill with real per-key actuation and live on-screen rendering.

---

<a id="wooden_labyrinth"></a>

### Wooden Labyrinth (`wooden_labyrinth`)

[![Wooden Labyrinth](images/tasks/wooden_labyrinth.jpg)](images/tasks/wooden_labyrinth.jpg)

- **Launch**: `revobench visualize --task wooden_labyrinth`
- **DTCH**: `D2-T3-C4-H2`
- [Download Blender video · 1.5× · 23.29 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/04_wooden_labyrinth__fossil_hall.mp4) · [24 Blender videos](TASK_VIDEOS.md#blender-25)
- **Skills**: `Lift Board` → `Guide Marble` → `Set Down`
- **What it does**: Lifts the wooden labyrinth board with both hands, tilts it smoothly along roll and pitch to guide the steel marble through the maze to the goal, and lowers the board back onto the table.
- **Good to know**: Three-step bimanual PhysX continuous balancing skill driven by real marble-and-wall contact dynamics.
