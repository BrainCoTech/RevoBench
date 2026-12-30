# RevoBench Tasks & Skills

**English** | [简体中文](TASKS.zh-CN.md) · [← Back to README](../README.md)

RevoBench currently bundles **101 interactive Isaac Sim scenes**, every one with built-in **Skills** and live camera & RevoSim MT tactile feedback. See the [Task Taxonomy & DTCH Rubric](TASK_TAXONOMY.md) to interpret each code.

All 101 tasks have thumbnails. The original 76 scenes have [native viewer recordings](TASK_VIDEOS.md#viewer-skills). The 25 Keep25 entries show previews and describe the target behavior. A preview does not certify a successful run. The three instrument recordings include stereo audio synthesized offline from simulated contacts. Earlier clips are in the [Blender archive](TASK_VIDEOS.md#blender-25).

> **How to use**: Run `revobench visualize --task <task_id>` or pick any scene from the alphabetical **Scene** dropdown. Multi-step skills unlock the next button once the previous step succeeds; scenes with **Run All** / **Finish All** can chain all steps continuously. You can take over with mouse **Direct Control** at any time, or press **Reset** to restore the initial layout. All scenes run locally in Isaac Sim 5.1.0 PhysX (except `beanbag_toss`, which resolves contacts in MuJoCo at 480 Hz and renders in Isaac Sim).

## Quick Index

| # | Task | Task ID | DTCH | Skills |
| ---: | --- | --- | --- | --- |
| 1 | [Install Desktop Memory and GPU](#assemble_desktop_gpu) | `assemble_desktop_gpu` | `D2-T2-C3-H3` | `Desktop GPU` |
| 2 | [Assemble a Gear Train](#assemble_gears) | `assemble_gears` | `D1-T2-C1-H2` | `Three gears` |
| 3 | [Assembly Bench](#assembly_bench) | `assembly_bench` | `D3-T3-C2-H2` | `Thread Nut`, `Mesh Gear`, `Insert Plug` (any order) |
| 4 | [Bakery Tongs](#bakery_tongs) | `bakery_tongs` | `D3-T2-C1-H2` | `Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs` |
| 5 | [Beanbag Toss](#beanbag_toss) | `beanbag_toss` | `D2-T3-C4-H2` | `Continuous Toss`, `Left → Right`, `Right → Left`, `Pick Up L`, `Pick Up R` |
| 6 | [Bun Weighing](#bun_weighing) | `bun_weighing` | `D3-T2-C1-H2` | `Target (g)` (`12`, `24`, `36`, `50`) → `Execute`, `Add One`, `Remove One` |
| 7 | [Carry Dutch Oven](#carry_dutch_oven) | `carry_dutch_oven` | `D2-T2-C3-H1` | `Carry Pot` |
| 8 | [Chopsticks and Saucer](#chopsticks_transfer) | `chopsticks_transfer` | `D3-T3-C4-H2` | `Chopsticks and raised saucer` |
| 9 | [Coffee Handle Turn](#coffee_handle_turn) | `coffee_handle_turn` | `D2-T2-C3-H2` | `Unlock & Relock` |
| 10 | [Coin Roll](#coin_roll) | `coin_roll` | `D4-T3-C4-H2` | `Left Hand` / `Right Hand` + `Roll Left`, `Roll Right`, `Toss to L`, `Toss to R` |
| 11 | [Concert Cello](#concert_cello) | `concert_cello` | `D3-T3-C4-H2` | `Bach · BWV 1007` |
| 12 | [Concert Harp](#concert_harp) | `concert_harp` | `D3-T3-C2-H2` | `Play Canon in D` |
| 13 | [Cube · Single Hand](#cube_reorient) | `cube_reorient` | `D4-T3-C1-H4` | `Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve` |
| 14 | [Deal 3 playing cards](#daily_tabletop_deal_playing_cards) | `daily_tabletop_deal_playing_cards` | `D1-T3-C1-H1` | `Deal 3 playing cards` |
| 15 | [Scrub Cup Interior](#daily_tabletop_scrub_cup_interior) | `daily_tabletop_scrub_cup_interior` | `D2-T3-C3-H2` | `Scrub cup interior` |
| 16 | [Sweep Waste Into Dustpan](#daily_tabletop_sweep_waste_into_dustpan) | `daily_tabletop_sweep_waste_into_dustpan` | `D2-T3-C3-H2` | `Sweep into Pan` |
| 17 | [Unscrew Bottle Cap](#daily_tabletop_unscrew_bottle_cap) | `daily_tabletop_unscrew_bottle_cap` | `D2-T3-C3-H2` | `Unscrew bottle cap` |
| 18 | [Desk Books](#desk_books) | `desk_books` | `D1-T2-C3-H2` | `Run All` / `Finish All` or `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine` |
| 19 | [Desk Cup](#desk_cup) | `desk_cup` | `D2-T2-C1-H2` | `Run All` / `Finish All` or `Store Scoop` → `Remove Lid` → `Hang Cup` |
| 20 | [Desk Drawer](#desk_drawer) | `desk_drawer` | `D1-T2-C2-H2` | `Run All` / `Finish All` or `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer` |
| 21 | [Desk Glasses](#desk_glasses) | `desk_glasses` | `D2-T2-C3-H2` | `Run All` / `Finish All` or `Fold Temples` → `Store Glasses` |
| 22 | [Desk Organization](#desk_organization) | `desk_organization` | `D1-T2-C2-H2` | `Run All` / `Finish All` or `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off` |
| 23 | [Desk Pens](#desk_pens) | `desk_pens` | `D1-T2-C3-H2` | `Run All` / `Finish All` or `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen` |
| 24 | [DJ Turntable](#dj_turntable) | `dj_turntable` | `D1-T2-C2-H2` | `DJ Set` |
| 25 | [Double Dice Reorient](#double_dice_reorient) | `double_dice_reorient` | `D4-T3-C2-H1` | `Left` (`1`–`6`), `Right` (`1`–`6`) → `Turn` |
| 26 | [Drumkit](#drumkit) | `drumkit` | `D2-T3-C2-H2` | `Rock Groove` |
| 27 | [Fasten Screw](#fasten_screw) | `fasten_screw` | `D3-T3-C1-H2` | `Pick Up` → `Fasten` → `Dock` |
| 28 | [Unfold and Refold a Phone](#fold_phone) | `fold_phone` | `D2-T2-C3-H2` | `Fold phone` |
| 29 | [Folder Store Pen](#folder_store_pen) | `folder_store_pen` | `D1-T2-C2-H3` | `Lift Pen` → `Open` → `Store Pen` → `Close` |
| 30 | [Fridge Drinks](#fridge_drinks) | `fridge_drinks` | `D2-T2-C2-H2` | `Open Door` → `Take Orange` → `Take Lime` → `Close Door` |
| 31 | [Fruit Basket](#fruit_basket) | `fruit_basket` | `D1-T1-C2-H1` | `Fill Basket` |
| 32 | [Hammer](#hammer) | `hammer` | `D2-T2-C1-H1` | `Pick Up Hammer` → `Drive Nail` |
| 33 | [Write Four Chinese Characters](#hanzi_pen_writing) | `hanzi_pen_writing` | `D2-T2-C1-H2` | `Writing pen` |
| 34 | [Insert Peg](#insert_peg) | `insert_peg` | `D1-T2-C1-H1` | `Insert Peg` |
| 35 | [Insert Pen](#insert_pen) | `insert_pen` | `D1-T1-C1-H1` | `Insert Pen` |
| 36 | [Insert Pipette](#insert_pipette) | `insert_pipette` | `D2-T2-C1-H1` | `Insert Pipette` |
| 37 | [Install DIMM Power On](#install_dimm_power_on) | `install_dimm_power_on` | `D1-T2-C3-H2` | `Install DIMM` → `Power On` |
| 38 | [Pour from a Kettle](#kettle_pour) | `kettle_pour` | `D2-T3-C1-H2` | `Kettle crossbar` |
| 39 | [Kitchen](#kitchen) | `kitchen` | `D2-T3-C3-H2` | `Serve from Wok` |
| 40 | [Lift a Basket by Its Handles](#lift_basket) | `lift_basket` | `D2-T2-C3-H2` | `Raise the handles and move a basket` |
| 41 | [Lift Bucket](#lift_bucket) | `lift_bucket` | `D1-T2-C1-H2` | `Carry Bucket` |
| 42 | [Lift Carton](#lift_carton) | `lift_carton` | `D1-T3-C3-H1` | `Refresh Target`, `Move Carton` |
| 43 | [Lift Kettle Lid](#lift_kettle_lid) | `lift_kettle_lid` | `D2-T2-C1-H2` | `Lift Lid` → `Lower Lid` |
| 44 | [Lift Pot Lid](#lift_pot_lid) | `lift_pot_lid` | `D2-T2-C1-H2` | `Lift Lid` → `Lower Lid` |
| 45 | [Make Burger](#make_burger) | `make_burger` | `D1-T1-C2-H2` | `Run All` / `Finish All` or `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top` |
| 46 | [Open Book](#open_book) | `open_book` | `D1-T2-C3-H2` | `Take Book` → `Set Down` → `Open` |
| 47 | [Open Fridge](#open_fridge) | `open_fridge` | `D2-T2-C1-H1` | `Open Fridge` |
| 48 | [Open a Laptop](#open_laptop) | `open_laptop` | `D1-T2-C1-H1` | `Laptop lid and base` |
| 49 | [Open Stapler](#open_stapler) | `open_stapler` | `D2-T2-C3-H2` | `Open` → `Load Strip` → `Close` |
| 50 | [Open and Close Scissors](#operate_scissors) | `operate_scissors` | `D3-T2-C1-H1` | `Scissor handles` |
| 51 | [Pen Spin](#pen_spin) | `pen_spin` | `D4-T3-C1-H1` | `Grasp & Start`, `Forward`, `Reverse`, `Stop` |
| 52 | [Plug Charger](#plug_charger) | `plug_charger` | `D1-T2-C1-H1` | `Plug In` |
| 53 | [Power Drill](#power_drill) | `power_drill` | `D2-T2-C1-H2` | `Pick Up Drill` → `Align` → `Put Back` |
| 54 | [Scoop a Golf Ball from a Bowl](#proposal_02_spoon_ball) | `proposal_02_spoon_ball` | `D2-T2-C1-H1` | `Spoon, bowl and ball` |
| 55 | [Move a Nut with Pliers](#proposal_03_pliers_nut) | `proposal_03_pliers_nut` | `D3-T3-C1-H1` | `Pliers and nut` |
| 56 | [Erase Board](#proposal_05_erase_board) | `proposal_05_erase_board` | `D2-T3-C3-H2` | `Erase board` |
| 57 | [Turn Bread](#proposal_07_turn_bread) | `proposal_07_turn_bread` | `D2-T3-C4-H2` | `Turn bread` |
| 58 | [Exchange Loads on a Tray](#proposal_100_balanced_tray_exchange) | `proposal_100_balanced_tray_exchange` | `D2-T3-C4-H3` | `Tray exchange` |
| 59 | [Reorient a Remote in Hand](#proposal_15_remote_regrasp) | `proposal_15_remote_regrasp` | `D4-T3-C1-H1` | `Remote in hand` |
| 60 | [Extract Brushpen](#proposal_16_extract_brushpen) | `proposal_16_extract_brushpen` | `D2-T3-C3-H2` | `Extract brushpen` |
| 61 | [Separate Nested Cups](#proposal_21_separate_nested_cups) | `proposal_21_separate_nested_cups` | `D2-T3-C3-H1` | `Separate nested cups` |
| 62 | [Pack Tetris](#proposal_24_pack_tetris) | `proposal_24_pack_tetris` | `D2-T2-C2-H2` | `Pack pieces` |
| 63 | [Reindex Tubes](#proposal_27_reindex_tubes) | `proposal_27_reindex_tubes` | `D1-T2-C1-H3` | `Swap tubes` |
| 64 | [Extract L Piece](#proposal_28_extract_l_piece) | `proposal_28_extract_l_piece` | `D2-T1-C1-H1` | `Turn through gap` |
| 65 | [Extract Bottom Book](#proposal_31_bottom_book) | `proposal_31_bottom_book` | `D2-T3-C3-H3` | `Unload and pull` |
| 66 | [Retrieve a Battery from a Gap](#proposal_33_battery_gap) | `proposal_33_battery_gap` | `D1-T2-C1-H1` | `Battery in the gap` |
| 67 | [Two Bottles One Grasp](#proposal_38_two_bottles_one_grasp) | `proposal_38_two_bottles_one_grasp` | `D3-T2-C1-H1` | `Move both bottles` |
| 68 | [Dumbbell Handover](#proposal_39_handoff_dumbbell) | `proposal_39_handoff_dumbbell` | `D2-T3-C3-H2` | `Hand over a dumbbell` |
| 69 | [Hat Brim Handover](#proposal_40_hat_brim) | `proposal_40_hat_brim` | `D2-T3-C3-H2` | `Regrip and turn` |
| 70 | [Roll and Catch](#proposal_43_roll_and_catch) | `proposal_43_roll_and_catch` | `D2-T2-C3-H2` | `Roll and catch` |
| 71 | [Stamp Notebook](#proposal_50_stamp_notebook) | `proposal_50_stamp_notebook` | `D2-T2-C1-H2` | `Stamp notebook` |
| 72 | [Two Tools Apple](#proposal_52_two_tools_apple) | `proposal_52_two_tools_apple` | `D2-T3-C4-H2` | `Transfer apple` |
| 73 | [Roller Sponge](#proposal_55_roller_sponge) | `proposal_55_roller_sponge` | `D2-T3-C3-H2` | `Roll over sponge` |
| 74 | [Wipe Plate Faces](#proposal_58_wipe_plate_faces) | `proposal_58_wipe_plate_faces` | `D2-T3-C3-H3` | `Wipe both faces` |
| 75 | [Ball Plate Level](#proposal_63_ball_plate_level) | `proposal_63_ball_plate_level` | `D2-T3-C4-H1` | `Carry the plate` |
| 76 | [Book Ramp Ball](#proposal_65_book_ramp_ball) | `proposal_65_book_ramp_ball` | `D2-T2-C2-H2` | `Build ramp and roll` |
| 77 | [Invert a Covered Bowl](#proposal_68_invert_bowl_plate) | `proposal_68_invert_bowl_plate` | `D2-T3-C4-H2` | `Bowl and cover plate` |
| 78 | [Meter Dice Cup](#proposal_71_meter_dice_cup) | `proposal_71_meter_dice_cup` | `D2-T3-C2-H2` | `Pour one at a time` |
| 79 | [Cup to Cup Ball](#proposal_72_cup_to_cup_ball) | `proposal_72_cup_to_cup_ball` | `D2-T2-C3-H2` | `Pour golf ball` |
| 80 | [Can Pyramid](#proposal_75_can_pyramid) | `proposal_75_can_pyramid` | `D1-T2-C2-H2` | `Stack cans` |
| 81 | [Utensil Safe Handover](#proposal_76_utensil_safe_handover) | `proposal_76_utensil_safe_handover` | `D2-T3-C3-H2` | `Hand over knife safely` |
| 82 | [Retrieve a Plate at the Table Edge](#proposal_88_edge_plate_retrieve) | `proposal_88_edge_plate_retrieve` | `D4-T3-C1-H2` | `Edge plate rim` |
| 83 | [Loaded Skillet Support](#proposal_91_loaded_skillet_support) | `proposal_91_loaded_skillet_support` | `D2-T3-C3-H1` | `Move loaded skillet` |
| 84 | [Pull Jenga Block](#pull_jenga_block) | `pull_jenga_block` | `D2-T3-C3-H3` | `Probe` → `Extract` → `Stack` |
| 85 | [Putt Golf Ball](#putt_golf_ball) | `putt_golf_ball` | `D2-T3-C3-H2` | `Bimanual golf putt` |
| 86 | [Rotate Knob](#rotate_knob) | `rotate_knob` | `D2-T3-C1-H1` | `Turn Knob` |
| 87 | [Turn and Return a Tube Cap](#rotate_tube_cap) | `rotate_tube_cap` | `D2-T2-C3-H1` | `Rotate and return cap` |
| 88 | [Ratchet Screwdriving](#screwdriving) | `screwdriving` | `D2-T3-C1-H1` | `Tighten a screw with a manual ratchet` |
| 89 | [Slide Utility Knife](#slide_utility_knife) | `slide_utility_knife` | `D3-T2-C3-H1` | `Extend and Retract` |
| 90 | [Solve Burr Puzzle](#solve_burr_puzzle) | `solve_burr_puzzle` | `D2-T3-C3-H3` | `Brace` → `Pull Key` → `Park Key` → `Lift Post` |
| 91 | [Tower of Hanoi](#solve_hanoi) | `solve_hanoi` | `D1-T2-C2-H4` | `Solve Hanoi` |
| 92 | [SOP Lab Pipetting](#sop_lab_pipetting) | `sop_lab_pipetting` | `D3-T2-C1-H2` | `Pick Up` → `Press` → `Dock` |
| 93 | [Replace and Retest a Module](#sop_module_repair) | `sop_module_repair` | `D3-T3-C3-H4` | `SOP module repair` |
| 94 | [Scan, Stamp and Dispatch a Parcel](#sop_qc_packaging) | `sop_qc_packaging` | `D3-T2-C3-H3` | `Scan, stamp and dispatch a parcel` |
| 95 | [Stack Blocks](#stack_blocks) | `stack_blocks` | `D1-T2-C1-H2` | `Stack Cylinder` → `Stack Cube` |
| 96 | [Swap DSLR Lens](#swap_dslr_lens) | `swap_dslr_lens` | `D2-T3-C3-H3` | `Remove 50mm` → `Mount 85mm` |
| 97 | [Tie Cow Hitch](#tie_cow_hitch) | `tie_cow_hitch` | `D2-T3-C4-H3` | `Tie cow hitch` |
| 98 | [Carry a Loaded Tray](#tray_carry) | `tray_carry` | `D2-T3-C3-H1` | `Tray and food` |
| 99 | [Type Text](#type_text) | `type_text` | `D1-T2-C2-H2` | `Text field` → `Type` |
| 100 | [Unroll Bamboo Mat](#unroll_bamboo_mat) | `unroll_bamboo_mat` | `D2-T3-C3-H2` | `Unroll bamboo mat` |
| 101 | [Wooden Labyrinth](#wooden_labyrinth) | `wooden_labyrinth` | `D2-T3-C4-H2` | `Lift Board` → `Guide Marble` → `Set Down` |

## All Tasks

---

<a id="assemble_desktop_gpu"></a>

### Install Desktop Memory and GPU (`assemble_desktop_gpu`)

[![Install Desktop Memory and GPU](images/tasks/assemble_desktop_gpu.jpg)](images/tasks/assemble_desktop_gpu.jpg)

- **Launch**: `revobench visualize --task assemble_desktop_gpu`
- **DTCH**: `D2-T2-C3-H3`
- **Skills**: `Desktop GPU`
- **What it does** Seat the memory module, insert the graphics card with both hands and press the power button.
- **Good to know** The verifier checks insertion depth at both ends of the graphics card before and after power-on.

---

<a id="assemble_gears"></a>

### Assemble a Gear Train (`assemble_gears`)

[![Assemble a Gear Train](images/tasks/assemble_gears.jpg)](images/tasks/assemble_gears.jpg)

- **Launch**: `revobench visualize --task assemble_gears`
- **DTCH**: `D1-T2-C1-H2`
- **Skills**: `Three gears`
- **What it does** Fit the three free gears onto their matching shafts and turn the driver to exercise the train.
- **Good to know** Check the seated gears after release, then compare the followers’ rotation directions and gear ratios.

---

<a id="assembly_bench"></a>

### Assembly Bench (`assembly_bench`)

[![Assembly Bench](images/tasks/assembly_bench.jpg)](images/tasks/assembly_bench.jpg)

- **Launch**: `revobench visualize --task assembly_bench`
- **DTCH**: `D3-T3-C2-H2`
- [Download full task recording · 0:50.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/assembly_bench.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Thread Nut`, `Mesh Gear`, `Insert Plug` (any order)
- **What it does**: Choose any station first. The left thumb and index roll the nut down a threaded post. The right hand meshes the 40-tooth center gear between two neighbors and seats the keyed plug.
- **Good to know**: The nut advances 4 mm per turn over 32 loaded strokes in two bursts. Each completed part stays in place. Both RevoSim MT targets follow the selected part.

---

<a id="bakery_tongs"></a>

### Bakery Tongs (`bakery_tongs`)

[![Bakery Tongs](images/tasks/bakery_tongs.jpg)](images/tasks/bakery_tongs.jpg)

- **Launch**: `revobench visualize --task bakery_tongs`
- **DTCH**: `D3-T2-C1-H2`
- [Download full task recording · 0:41.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/bakery_tongs.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs`
- **What it does**: The right hand picks up the spring tongs, serves the split loaf and then the sesame loaf, and puts the tongs back.
- **Good to know**: Squeeze both arms until the jaws contact the crust, keep them closed during each lift and open them over the serving tray.

---

<a id="beanbag_toss"></a>

### Beanbag Toss (`beanbag_toss`)

[![Beanbag Toss](images/tasks/beanbag_toss.jpg)](images/tasks/beanbag_toss.jpg)

- **Launch**: `revobench visualize --task beanbag_toss`
- **DTCH**: `D2-T3-C4-H2`
- [Download full task recording · 0:17.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/beanbag_toss.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Continuous Toss`, `Left → Right`, `Right → Left`, `Pick Up L`, `Pick Up R`
- **What it does**: Throws a beanbag between the robot's left and right palms, picks it up from fixed left or right tabletop spots with palm-up recovery, or chains six alternating catches with **Continuous Toss**.
- **Good to know**: All five buttons share a vision-and-touch DAgger student policy (60 Hz) taking 256×192 head RGB, six normal loads per hand (five fingers + palm, in N), and its own command history—no privileged object state, measured joint angles, button IDs, or demo videos. Contacts are resolved in MuJoCo at 480 Hz and rendered in Isaac Sim; physical state and policy memory persist across chained buttons. Use **Reset** after a drop.

---

<a id="bun_weighing"></a>

### Bun Weighing (`bun_weighing`)

[![Bun Weighing](images/tasks/bun_weighing.jpg)](images/tasks/bun_weighing.jpg)

- **Launch**: `revobench visualize --task bun_weighing`
- **DTCH**: `D3-T2-C1-H2`
- [Download full task recording · 1:09.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/bun_weighing.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Target (g)` (`12`, `24`, `36`, `50`) → `Execute`, `Add One`, `Remove One`
- **What it does**: Select 12, 24, 36 or 50 g. The right hand uses spring tongs to transfer buns to the scale, then returns the tongs.
- **Good to know**: **Execute** starts a new weighing run. **Add One** and **Remove One** adjust the current load by one bun and preserve the other placements.

---

<a id="carry_dutch_oven"></a>

### Carry Dutch Oven (`carry_dutch_oven`)

[![Carry Dutch Oven](images/tasks/carry_dutch_oven.jpg)](images/tasks/carry_dutch_oven.jpg)

- **Launch**: `revobench visualize --task carry_dutch_oven`
- **DTCH**: `D2-T2-C3-H1`
- [Download full task recording · 0:18.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/carry_dutch_oven.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Carry Pot`
- **What it does**: Both hands take the side handles, lift the pot at least 60 mm and carry it to the target before setting it down.
- **Good to know**: Each thumb presses from above while the index and middle fingers support the handle from below. Keep the pot level until the table takes the load.

---

<a id="chopsticks_transfer"></a>

### Chopsticks and Saucer (`chopsticks_transfer`)

[![Chopsticks and Saucer](images/tasks/chopsticks_transfer.jpg)](images/tasks/chopsticks_transfer.jpg)

- **Launch**: `revobench visualize --task chopsticks_transfer`
- **DTCH**: `D3-T3-C4-H2`
- **Skills**: `Chopsticks and raised saucer`
- **What it does** Lift both chopsticks, pinch the sushi and catch it on the raised saucer. Return the chopsticks to their rest.
- **Good to know** The verifier checks the gap between the tips and rejects direct hand contact with the food.

---

<a id="coffee_handle_turn"></a>

### Coffee Handle Turn (`coffee_handle_turn`)

[![Coffee Handle Turn](images/tasks/coffee_handle_turn.jpg)](images/tasks/coffee_handle_turn.jpg)

- **Launch**: `revobench visualize --task coffee_handle_turn`
- **DTCH**: `D2-T2-C3-H2`
- [Download full task recording · 0:24.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/coffee_handle_turn.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Unlock & Relock`
- **What it does**: The right hand turns the portafilter about 50° to unlock it while the left supports the twin spouts. The hands lower it clear of the group head, lift it through the slots and turn it back to lock.
- **Good to know**: The portafilter is free once its three lugs clear the head. After both hands withdraw, the head must support it for at least 1.5 seconds.

---

<a id="coin_roll"></a>

### Coin Roll (`coin_roll`)

[![Coin Roll](images/tasks/coin_roll.jpg)](images/tasks/coin_roll.jpg)

- **Launch**: `revobench visualize --task coin_roll`
- **DTCH**: `D4-T3-C4-H2`
- [Download full task recording · 0:11.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/coin_roll.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Left Hand` / `Right Hand` + `Roll Left`, `Roll Right`, `Toss to L`, `Toss to R`
- **What it does**: Rolls a free coin across four finger backs (three flips per roll) and tosses it directly to the opposite hand for a catch and optional return toss. **Toss to L** / **Toss to R** runs a direct roll-and-throw to the named receiving hand.
- **Good to know**: Runs locally in Isaac Sim 5.1.0 PhysX at 480 Hz with 60 Hz offline open-loop joint trajectories (no RL; does not adapt to arbitrary mid-air disturbances). The viewer checks support order, flips, free flight, and stable catch, and carries over the same free rigid coin across chained actions. Index launches allow a return toss; little-finger launches end on catch. Click **Reset** after a drop.

---

<a id="concert_cello"></a>

### Concert Cello (`concert_cello`)

[![Concert Cello](images/tasks/concert_cello.jpg)](images/tasks/concert_cello.jpg)

- **Launch**: `revobench visualize --task concert_cello`
- **DTCH**: `D3-T3-C4-H2`
- [Download full task recording · 0:18.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/concert_cello.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Bach · BWV 1007`
- **What it does**: Plays the opening 16-note Bach Cello Suite No. 1 Prelude (BWV 1007) motif on a 4/4 cello supported by a passive 2-DoF endpin socket, using left-hand four-finger stopping and right-hand down-bow/up-bow strokes with a completely free 6-DoF bow.
- **Good to know**: 480 Hz CPU PhysX contact forces and bow velocities directly drive the contact-synchronized cello audio synthesis (`concert_cello_audio.py`) while RevoSim MT tracks left-hand string imprints and right-hand bow grip.

---

<a id="concert_harp"></a>

### Concert Harp (`concert_harp`)

[![Concert Harp](images/tasks/concert_harp.jpg)](images/tasks/concert_harp.jpg)

- **Launch**: `revobench visualize --task concert_harp`
- **DTCH**: `D3-T3-C2-H2`
- [Download full task recording · 0:17.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/concert_harp.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Play Canon in D`
- **What it does**: Performs a 42-note bimanual arrangement of Pachelbel's Canon in D on a 32-string passive dynamic concert harp (64 rigid string spans and 96 passive joints), deflecting and releasing each string with arched thumb-through-ring fingers followed by palm closure.
- **Good to know**: Measured 480 Hz fingertip deflection and string-release events drive contact-synchronized audio (`concert_harp_audio.py`), with zero adjacent-string hits and full RevoSim MT tracking across both hands.

---

<a id="cube_reorient"></a>

### Cube · Single Hand (`cube_reorient`)

[![Cube · Single Hand](images/tasks/cube_reorient.jpg)](images/tasks/cube_reorient.jpg)

- **Launch**: `revobench visualize --task cube_reorient`
- **DTCH**: `D4-T3-C1-H4`
- [Download full task recording · 0:11.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/cube_reorient.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve`
- **What it does**: Scrambles the Rubik's cube (preset tested starts or 3/6 random quarter turns), then reorients the cube in the right palm and twists individual faces to solve it while both arms move naturally.
- **Good to know**: Combines a Kociemba solver with a bundled PyTorch reorientation policy (`teacher.pt`) and live fingertip/palm tactile rendering. The built-in policy solves all seven presets with cubelet-to-cubelet penetration within 0.5 mm, while rigid hand-to-cube penetration and hand self-contact still fail the full contact check (`tests/run_cube_contacts.py`). This skill is provided as an interactive RL demonstration baseline rather than a contact-validated baseline, and preset results do not establish a success rate for random scrambles.

---

<a id="daily_tabletop_deal_playing_cards"></a>

### Deal 3 playing cards (`daily_tabletop_deal_playing_cards`)

[![Deal 3 playing cards](images/tasks/daily_tabletop_deal_playing_cards.jpg)](images/tasks/daily_tabletop_deal_playing_cards.jpg)

- **Launch**: `revobench visualize --task daily_tabletop_deal_playing_cards`
- **DTCH**: `D1-T3-C1-H1`
- **Skills**: `Deal 3 playing cards`
- **What it does** Deal the top three cards from a six-card stack one at a time. Leave the other three in the tray.
- **Good to know** Cards 6, 5 and 4 must leave in order. All six must remain still and free of hand contact for the last second.

---

<a id="daily_tabletop_scrub_cup_interior"></a>

### Scrub Cup Interior (`daily_tabletop_scrub_cup_interior`)

[![Scrub Cup Interior](images/tasks/daily_tabletop_scrub_cup_interior.jpg)](images/tasks/daily_tabletop_scrub_cup_interior.jpg)

- **Launch**: `revobench visualize --task daily_tabletop_scrub_cup_interior`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:24.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/daily_tabletop_scrub_cup_interior.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Scrub cup interior`
- **What it does**: The left hand steadies the mug while the right inserts the brush, scrubs the inside wall and withdraws it.
- **Good to know**: The brush must stay loaded against the inner wall as it sweeps at least 270° across three or more quadrants.

---

<a id="daily_tabletop_sweep_waste_into_dustpan"></a>

### Sweep Waste Into Dustpan (`daily_tabletop_sweep_waste_into_dustpan`)

[![Sweep Waste Into Dustpan](images/tasks/daily_tabletop_sweep_waste_into_dustpan.jpg)](images/tasks/daily_tabletop_sweep_waste_into_dustpan.jpg)

- **Launch**: `revobench visualize --task daily_tabletop_sweep_waste_into_dustpan`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:11.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/daily_tabletop_sweep_waste_into_dustpan.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Sweep into Pan`
- **What it does**: The left hand holds the dustpan at the table while the right sweeps three paper balls over the lip in one stroke.
- **Good to know**: The bristles must drive each ball into the pan. All three must stay inside after the brush withdraws.

---

<a id="daily_tabletop_unscrew_bottle_cap"></a>

### Unscrew Bottle Cap (`daily_tabletop_unscrew_bottle_cap`)

[![Unscrew Bottle Cap](images/tasks/daily_tabletop_unscrew_bottle_cap.jpg)](images/tasks/daily_tabletop_unscrew_bottle_cap.jpg)

- **Launch**: `revobench visualize --task daily_tabletop_unscrew_bottle_cap`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:18.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/daily_tabletop_unscrew_bottle_cap.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Unscrew bottle cap`
- **What it does**: The left hand braces an upright 450 mL PET bottle. The right hand turns the ribbed cap until its three lugs clear the helical ramps, then lifts it off and sets it aside.
- **Good to know**: The ramp contacts lift the cap as it turns. Keep the bottle within 20 mm of its starting position. The tactile target is `Bottle + cap`.

---

<a id="desk_books"></a>

### Desk Books (`desk_books`)

[![Desk Books](images/tasks/desk_books.jpg)](images/tasks/desk_books.jpg)

- **Launch**: `revobench visualize --task desk_books`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 0:43.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_books.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine`
- **What it does**: The left fingers hook the open cover and close it as the right hand braces the book. Both hands then shelve Orbit, Atlas and Alpine in that order.
- **Good to know**: Clamp the edges of each book with flat hands. Check support after every release, including the books already stacked on the shelf.

---

<a id="desk_cup"></a>

### Desk Cup (`desk_cup`)

[![Desk Cup](images/tasks/desk_cup.jpg)](images/tasks/desk_cup.jpg)

- **Launch**: `revobench visualize --task desk_cup`
- **DTCH**: `D2-T2-C1-H2`
- [Download full task recording · 0:41.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_cup.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Store Scoop` → `Remove Lid` → `Hang Cup`
- **What it does**: The right hand puts the scoop in the tray, moves the lid from the mug to a separate compartment, then lifts and turns the mug onto a branch of the stand.
- **Good to know**: Guide the branch under the rim as the mug turns upward. Transfer the load before release and leave the scoop and lid seated in the tray.

---

<a id="desk_drawer"></a>

### Desk Drawer (`desk_drawer`)

[![Desk Drawer](images/tasks/desk_drawer.jpg)](images/tasks/desk_drawer.jpg)

- **Launch**: `revobench visualize --task desk_drawer`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 0:40.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_drawer.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer`
- **What it does**: The right hand clears a paper ball into the bin and pulls the drawer open with its index finger. The left hand stores the eraser and the right stores the pocket stapler, then pushes the drawer shut.
- **Good to know**: The drawer slides passively along a 180 mm rail. After closure, both items must still rest in their own felt-lined recesses.

---

<a id="desk_glasses"></a>

### Desk Glasses (`desk_glasses`)

[![Desk Glasses](images/tasks/desk_glasses.jpg)](images/tasks/desk_glasses.jpg)

- **Launch**: `revobench visualize --task desk_glasses`
- **DTCH**: `D2-T2-C3-H2`
- [Download full task recording · 0:18.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_glasses.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Fold Temples` → `Store Glasses`
- **What it does**: The left hand folds the inner temple first, then the right folds the outer one. The opposite thumb braces the frame during each fold. The right hand lifts the folded glasses into the case.
- **Good to know**: Keep the thumb on the frame and the index, middle and ring fingers on the folded stack until the lining supports the glasses.

---

<a id="desk_organization"></a>

### Desk Organization (`desk_organization`)

[![Desk Organization](images/tasks/desk_organization.jpg)](images/tasks/desk_organization.jpg)

- **Launch**: `revobench visualize --task desk_organization`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 1:10.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_organization.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off`
- **What it does**: Drops two paper balls into the desk bin one by one, docks the smartphone on its charging stand, hangs the over-ear headphones on their stand, and presses the spring lamp switch with the left index finger to turn off the light.
- **Good to know**: Five-step composable **Desk** scene with physical switch actuation, **Run All** / **Finish All**, and per-step tactile target switching (`paper_ball_2`, `paper_ball_1`, `smartphone`, `over_ear_headphones`, `switch_key`).

---

<a id="desk_pens"></a>

### Desk Pens (`desk_pens`)

[![Desk Pens](images/tasks/desk_pens.jpg)](images/tasks/desk_pens.jpg)

- **Launch**: `revobench visualize --task desk_pens`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 1:22.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_pens.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen`
- **What it does**: The left hand holds the marker while the right presses the cap to its shoulder. Store the capped marker in the cup, then use the right hand to sort the blue, amber and green pens into matching wells.
- **Good to know**: A two-pad grip about 30 mm off center lets each loose pen pivot under gravity. Check all earlier placements after each release.

---

<a id="dj_turntable"></a>

### DJ Turntable (`dj_turntable`)

[![DJ Turntable](images/tasks/dj_turntable.jpg)](images/tasks/dj_turntable.jpg)

- **Launch**: `revobench visualize --task dj_turntable`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 0:13.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/dj_turntable.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `DJ Set`
- **What it does**: The left index finger scratches the free platter forward and back on each beat. The right index plays the four spring pads in the order 1, 2, 3, 4, 3, 1, 4, 2.
- **Good to know**: Each beat needs friction-driven motion in both directions and more than 2 mm of travel on the correct pad. Let the pad spring back between hits.

---

<a id="double_dice_reorient"></a>

### Double Dice Reorient (`double_dice_reorient`)

[![Double Dice Reorient](images/tasks/double_dice_reorient.jpg)](images/tasks/double_dice_reorient.jpg)

- **Launch**: `revobench visualize --task double_dice_reorient`
- **DTCH**: `D4-T3-C2-H1`
- [Download full task recording · 0:03.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/double_dice_reorient.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Left` (`1`–`6`), `Right` (`1`–`6`) → `Turn`
- **What it does**: Each `Turn` starts independently with both dice showing 1 in upturned palms. The fingers roll each die in hand and correct its tilt using orientation feedback.
- **Good to know**: Choose any of 36 left/right face pairs. The final check requires both target faces to point up while at least two fingertips on each hand remain in contact with its die.

---

<a id="drumkit"></a>

### Drumkit (`drumkit`)

[![Drumkit](images/tasks/drumkit.jpg)](images/tasks/drumkit.jpg)

- **Launch**: `revobench visualize --task drumkit`
- **DTCH**: `D2-T3-C2-H2`
- [Download full task recording · 0:16.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/drumkit.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Rock Groove`
- **What it does**: Holds two free 6-DoF 5A drumsticks in a full-wrap matched grip and plays a 54-hit bimanual rock groove across a passive four-piece kit (snare drum, floor tom, crash cymbal, and ride cymbal).
- **Good to know**: Measured 480 Hz stick-head impact impulses and drum/cymbal passive joint responses drive contact-synchronized stereo percussion synthesis (`drumkit_audio.py`) alongside live RevoSim MT grip tracking.

---

<a id="fasten_screw"></a>

### Fasten Screw (`fasten_screw`)

[![Fasten Screw](images/tasks/fasten_screw.jpg)](images/tasks/fasten_screw.jpg)

- **Launch**: `revobench visualize --task fasten_screw`
- **DTCH**: `D3-T3-C1-H2`
- [Download full task recording · 0:27.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/fasten_screw.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pick Up` → `Fasten` → `Dock`
- **What it does**: The right hand lifts a cordless driver from its stand and fits the hex socket over the screw head. The index finger squeezes the trigger while the thumb and three lower fingers hold the handle.
- **Good to know**: Keep the socket loaded as the screw advances 6 mm per turn. After at least 3.85 turns and 23–24.1 mm of travel, release the trigger and dock the driver.

---

<a id="fold_phone"></a>

### Unfold and Refold a Phone (`fold_phone`)

[![Unfold and Refold a Phone](images/tasks/fold_phone.jpg)](images/tasks/fold_phone.jpg)

- **Launch**: `revobench visualize --task fold_phone`
- **DTCH**: `D2-T2-C3-H2`
- **Skills**: `Fold phone`
- **What it does** Start with the phone closed. Unfold it, lift and lower it while open, then fold it shut again.
- **Good to know** Both hinges must travel. The phone must remain closed on the table after release.

---

<a id="folder_store_pen"></a>

### Folder Store Pen (`folder_store_pen`)

[![Folder Store Pen](images/tasks/folder_store_pen.jpg)](images/tasks/folder_store_pen.jpg)

- **Launch**: `revobench visualize --task folder_store_pen`
- **DTCH**: `D1-T2-C2-H3`
- [Download full task recording · 0:44.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/folder_store_pen.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Lift Pen` → `Open` → `Store Pen` → `Close`
- **What it does**: The right hand holds the pen in the air while the left index opens the folder. The right places the pen inside and withdraws, then the left closes the cover.
- **Good to know**: Open the cover past 100° to clear the insertion path. At the end the cover must be within 5° of closed with the pen still inside.

---

<a id="fridge_drinks"></a>

### Fridge Drinks (`fridge_drinks`)

[![Fridge Drinks](images/tasks/fridge_drinks.jpg)](images/tasks/fridge_drinks.jpg)

- **Launch**: `revobench visualize --task fridge_drinks`
- **DTCH**: `D2-T2-C2-H2`
- [Download full task recording · 0:30.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/fridge_drinks.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Open Door` → `Take Orange` → `Take Lime` → `Close Door`
- **What it does**: Pulls open the tabletop mini-fridge door (~80°) by its vertical handle with the right hand, retrieves the orange and lime bottles sequentially with the left hand and sets both upright on the table, then pushes the handle shut with the right hand.
- **Good to know**: Uses quintic B-spline arm blending to smooth transitions between waypoints (including flowing directly from placing the orange bottle to reaching the lime bottle) while keeping contact-verified grasps, upright settling checks, and passive door hinge physics. Tactile target switches across `door`, `orange`, `lime`, and `door`.

---

<a id="fruit_basket"></a>

### Fruit Basket (`fruit_basket`)

[![Fruit Basket](images/tasks/fruit_basket.jpg)](images/tasks/fruit_basket.jpg)

- **Launch**: `revobench visualize --task fruit_basket`
- **DTCH**: `D1-T1-C2-H1`
- [Download full task recording · 0:13.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/fruit_basket.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Fill Basket`
- **What it does**: Alternates hands continuously to pick five fruits (apple, lemon, lime, tangerine, pear) and release each into the wicker basket—while one hand carries a fruit over the basket, the other reaches for the next.
- **Good to know**: Contact-driven PhysX skill in a fixed layout with five free rigid fruits and a free rigid basket. Checks opposing thumb-and-fingertip contact over the rim and verifies that all five fruits settle inside the upright basket below its rim. The tactile panel tracks each fruit in turn.

---

<a id="hammer"></a>

### Hammer (`hammer`)

[![Hammer](images/tasks/hammer.jpg)](images/tasks/hammer.jpg)

- **Launch**: `revobench visualize --task hammer`
- **DTCH**: `D2-T2-C1-H1`
- [Download full task recording · 0:12.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/hammer.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pick Up Hammer` → `Drive Nail`
- **What it does**: The right hand picks up the hammer, turns the striking face toward the nail and drives it with two to four separate blows.
- **Good to know**: Lift the head between strikes. The nail must travel at least 50 mm, with each advance caused by an impact and no drift between blows.

---

<a id="hanzi_pen_writing"></a>

### Write Four Chinese Characters (`hanzi_pen_writing`)

[![Write Four Chinese Characters](images/tasks/hanzi_pen_writing.jpg)](images/tasks/hanzi_pen_writing.jpg)

- **Launch**: `revobench visualize --task hanzi_pen_writing`
- **DTCH**: `D2-T2-C1-H2`
- **Skills**: `Writing pen`
- **What it does** Trace the 38 strokes of 强脑科技 with the pen, lifting the nib between strokes.
- **Good to know** The verifier measures nib force and coverage along each stroke and checks clearance during pen lifts.

---

<a id="insert_peg"></a>

### Insert Peg (`insert_peg`)

[![Insert Peg](images/tasks/insert_peg.jpg)](images/tasks/insert_peg.jpg)

- **Launch**: `revobench visualize --task insert_peg`
- **DTCH**: `D1-T2-C1-H1`
- [Download full task recording · 0:17.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/insert_peg.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Insert Peg`
- **What it does**: The left hand picks up an upright square peg, turns it 90° and feeds it horizontally through the square bore.
- **Good to know**: Push until the amber band clears the face of the fixture. The peg must remain seated after the fingers release and withdraw.

---

<a id="insert_pen"></a>

### Insert Pen (`insert_pen`)

[![Insert Pen](images/tasks/insert_pen.jpg)](images/tasks/insert_pen.jpg)

- **Launch**: `revobench visualize --task insert_pen`
- **DTCH**: `D1-T1-C1-H1`
- [Download full task recording · 0:22.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/insert_pen.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Insert Pen`
- **What it does**: The left thumb, index and middle finger pick up the horizontal pen. The wrist turns it upright and guides the capped end into the vacant compartment of the desk organizer.
- **Good to know**: Leave the three neighboring tools undisturbed. The pen must stand in its well for five seconds after release.

---

<a id="insert_pipette"></a>

### Insert Pipette (`insert_pipette`)

[![Insert Pipette](images/tasks/insert_pipette.jpg)](images/tasks/insert_pipette.jpg)

- **Launch**: `revobench visualize --task insert_pipette`
- **DTCH**: `D2-T2-C1-H1`
- [Download full task recording · 0:17.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/insert_pipette.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Insert Pipette`
- **What it does**: The left hand lifts the pipette from its tray supports with a three-finger grip, turns it upright and lowers the tip through the flask opening.
- **Good to know**: Hold the tip 40–60 mm below the rim for two seconds. All three pads must stay loaded and the pipette must clear the glass.

---

<a id="install_dimm_power_on"></a>

### Install DIMM Power On (`install_dimm_power_on`)

[![Install DIMM Power On](images/tasks/install_dimm_power_on.jpg)](images/tasks/install_dimm_power_on.jpg)

- **Launch**: `revobench visualize --task install_dimm_power_on`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 0:21.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/install_dimm_power_on.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Install DIMM` → `Power On`
- **What it does**: Default startup scene: seats a memory module into the motherboard DIMM slot with both hands, then presses the chassis power button with the right index finger to turn on the LEDs and fans.
- **Good to know**: Two-step PhysX skill checking secure DIMM seating before enabling **Power On**; tactile target switches from `dimm` to `power_cap`.

---

<a id="kettle_pour"></a>

### Pour from a Kettle (`kettle_pour`)

[![Pour from a Kettle](images/tasks/kettle_pour.jpg)](images/tasks/kettle_pour.jpg)

- **Launch**: `revobench visualize --task kettle_pour`
- **DTCH**: `D2-T3-C1-H2`
- **Skills**: `Kettle crossbar`
- **What it does** Use a right-handed forehand grip on the top bar, lift the kettle and tilt the spout over the cup. Return the kettle upright.
- **Good to know** The contents are 36 simulated particles. At least 18 must travel through the spout and reach the cup.

---

<a id="kitchen"></a>

### Kitchen (`kitchen`)

[![Kitchen](images/tasks/kitchen.jpg)](images/tasks/kitchen.jpg)

- **Launch**: `revobench visualize --task kitchen`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:46.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/kitchen.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Serve from Wok`
- **What it does**: The left hand steadies the wok while the right serves five pieces with a spatula in three passes. Scoop the potato and carrot together, then the mushroom, then the beef and pork.
- **Good to know**: Each piece must cross the gap on the blade and settle inside the bowl. Keep wok drift below 5 mm, return the spatula to the table and release both handles.

---

<a id="lift_basket"></a>

### Lift a Basket by Its Handles (`lift_basket`)

[![Lift a Basket by Its Handles](images/tasks/lift_basket.jpg)](images/tasks/lift_basket.jpg)

- **Launch**: `revobench visualize --task lift_basket`
- **DTCH**: `D2-T2-C3-H2`
- **Skills**: `Raise the handles and move a basket`
- **What it does** Raise the two hinged handles, lift the basket with one hand on each handle and carry it to the target.
- **Good to know** The two handles must turn in opposite directions before the basket rises 6 cm. The checks measure load at each handle.

---

<a id="lift_bucket"></a>

### Lift Bucket (`lift_bucket`)

[![Lift Bucket](images/tasks/lift_bucket.jpg)](images/tasks/lift_bucket.jpg)

- **Launch**: `revobench visualize --task lift_bucket`
- **DTCH**: `D1-T2-C1-H2`
- [Download full task recording · 0:26.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/lift_bucket.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Carry Bucket`
- **What it does**: The right hand approaches palm up and hooks the swinging bail from below. The grip rolls over the index finger as the handle swings upright, then the hand lifts and carries the bucket.
- **Good to know**: Raise the handle before lifting the bucket at least 60 mm. Set the bucket down upright at the goal before releasing the bail.

---

<a id="lift_carton"></a>

### Lift Carton (`lift_carton`)

[![Lift Carton](images/tasks/lift_carton.jpg)](images/tasks/lift_carton.jpg)

- **Launch**: `revobench visualize --task lift_carton`
- **DTCH**: `D1-T3-C3-H1`
- [Download full task recording · 0:16.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/lift_carton.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Refresh Target`, `Move Carton`
- **What it does**: Hugs and lifts the cardboard carton bimanually and places it at the highlighted target pose; click **Refresh Target** anytime before moving to randomize the target position and yaw.
- **Good to know**: Supports randomized target pose generation inside the reachable workspace and verifies stable bimanual transport and placement.

---

<a id="lift_kettle_lid"></a>

### Lift Kettle Lid (`lift_kettle_lid`)

[![Lift Kettle Lid](images/tasks/lift_kettle_lid.jpg)](images/tasks/lift_kettle_lid.jpg)

- **Launch**: `revobench visualize --task lift_kettle_lid`
- **DTCH**: `D2-T2-C1-H2`
- [Download full task recording · 0:32.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/lift_kettle_lid.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Lift Lid` → `Lower Lid`
- **What it does**: **Lift Lid** uses the right thumb, index and middle finger to lift the loose lid by its knob and leave it upright on the table. **Lower Lid** picks it up again and returns it to the kettle.
- **Good to know**: Let go completely between transfers. Align the lid tab with the notch so the lid sits flush after release.

---

<a id="lift_pot_lid"></a>

### Lift Pot Lid (`lift_pot_lid`)

[![Lift Pot Lid](images/tasks/lift_pot_lid.jpg)](images/tasks/lift_pot_lid.jpg)

- **Launch**: `revobench visualize --task lift_pot_lid`
- **DTCH**: `D2-T2-C1-H2`
- [Download full task recording · 0:27.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/lift_pot_lid.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Lift Lid` → `Lower Lid`
- **What it does**: `Lift Lid` uses three fingers of the right hand to lift the free lid off the pot and set it on the table. `Lower Lid` regrasps the handle from the table and seats the lid level on the rim.
- **Good to know**: Each step ends only when the lid rests level on the intended surface with the hand clear. The pot must stay in place throughout.

---

<a id="make_burger"></a>

### Make Burger (`make_burger`)

[![Make Burger](images/tasks/make_burger.jpg)](images/tasks/make_burger.jpg)

- **Launch**: `revobench visualize --task make_burger`
- **DTCH**: `D1-T1-C2-H2`
- [Download full task recording · 0:20.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/make_burger.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Run All` / `Finish All` or `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top`
- **What it does**: Build the burger from the bottom bun up, adding the patty, cheese, tomato, lettuce and top bun in order.
- **Good to know**: Use **Run All** for the entire stack or choose one layer at a time. **Finish All** continues from the layers already placed.

---

<a id="open_book"></a>

### Open Book (`open_book`)

[![Open Book](images/tasks/open_book.jpg)](images/tasks/open_book.jpg)

- **Launch**: `revobench visualize --task open_book`
- **DTCH**: `D1-T2-C3-H2`
- [Download full task recording · 0:21.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/open_book.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Take Book` → `Set Down` → `Open`
- **What it does**: Both hands slide the closed book out of the shelf and set it on the desk. The left hand steadies the book while the right fingers hook and open the cover.
- **Good to know**: Keep the book closed during the transfer. At the reading position, open it until both halves rest on the desk.

---

<a id="open_fridge"></a>

### Open Fridge (`open_fridge`)

[![Open Fridge](images/tasks/open_fridge.jpg)](images/tasks/open_fridge.jpg)

- **Launch**: `revobench visualize --task open_fridge`
- **DTCH**: `D2-T2-C1-H1`
- [Download full task recording · 0:08.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/open_fridge.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Open Fridge`
- **What it does**: RevoTron faces a freestanding fridge-freezer; the right fingertips hook behind the vertical handle and sweep along an arc to open the upper refrigerator door roughly 60° while the lower freezer stays shut.
- **Good to know**: Contact-driven PhysX skill on a passively damped door hinge. Checks multi-finger contact on the handle during the pull and verifies that the door remains settled at ≥ 50° open after withdrawal. **Reset** closes the door.

---

<a id="open_laptop"></a>

### Open a Laptop (`open_laptop`)

[![Open a Laptop](images/tasks/open_laptop.jpg)](images/tasks/open_laptop.jpg)

- **Launch**: `revobench visualize --task open_laptop`
- **DTCH**: `D1-T2-C1-H1`
- **Skills**: `Laptop lid and base`
- **What it does** Lift the front edge of the display and rotate the lid open on its passive hinge.
- **Good to know** The verifier tracks the opening angle and checks that the lid holds its position after the hand withdraws.

---

<a id="open_stapler"></a>

### Open Stapler (`open_stapler`)

[![Open Stapler](images/tasks/open_stapler.jpg)](images/tasks/open_stapler.jpg)

- **Launch**: `revobench visualize --task open_stapler`
- **DTCH**: `D2-T2-C3-H2`
- [Download full task recording · 0:27.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/open_stapler.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Open` → `Load Strip` → `Close`
- **What it does**: The left hand braces the base while the right opens the lid. With the lid standing open, the right hand places a strip of staples in the magazine. The left hand closes the lid.
- **Good to know**: The lid must stay open at least 95° without support. After closure it must be within 1° of shut, with both hands clear and the strip resting level on the magazine floor.

---

<a id="operate_scissors"></a>

### Open and Close Scissors (`operate_scissors`)

[![Open and Close Scissors](images/tasks/operate_scissors.jpg)](images/tasks/operate_scissors.jpg)

- **Launch**: `revobench visualize --task operate_scissors`
- **DTCH**: `D3-T2-C1-H1`
- **Skills**: `Scissor handles`
- **What it does** Use the right thumb and middle finger to spread the handles, close them again and leave the scissors on the table.
- **Good to know** Open through at least 75% of the hinge range, then close to within 10%. Left-hand contact invalidates the attempt.

---

<a id="pen_spin"></a>

### Pen Spin (`pen_spin`)

[![Pen Spin](images/tasks/pen_spin.jpg)](images/tasks/pen_spin.jpg)

- **Launch**: `revobench visualize --task pen_spin`
- **DTCH**: `D4-T3-C1-H1`
- [Download full task recording · 0:07.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/pen_spin.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Grasp & Start`, `Forward`, `Reverse`, `Stop`
- **What it does**: Grasps the pen in the right hand and starts continuous in-hand pen spinning; switch between **Forward**, **Reverse**, and **Stop** interactively to change spin direction or brake and hold.
- **Good to know**: Driven by a bundled ONNX RL policy (`policy_v40.onnx`) running in real time with full fingertip and palm tactile visualization.

---

<a id="plug_charger"></a>

### Plug Charger (`plug_charger`)

[![Plug Charger](images/tasks/plug_charger.jpg)](images/tasks/plug_charger.jpg)

- **Launch**: `revobench visualize --task plug_charger`
- **DTCH**: `D1-T2-C1-H1`
- [Download full task recording · 0:20.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/plug_charger.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Plug In`
- **What it does**: The left hand picks up the charger, aligns both flat blades with the socket slots, pushes it straight in and lets go.
- **Good to know**: Both blades must fit inside their slots. After release the shallower tip must remain 15.5–17 mm inside the socket.

---

<a id="power_drill"></a>

### Power Drill (`power_drill`)

[![Power Drill](images/tasks/power_drill.jpg)](images/tasks/power_drill.jpg)

- **Launch**: `revobench visualize --task power_drill`
- **DTCH**: `D2-T2-C1-H2`
- [Download full task recording · 0:28.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/power_drill.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pick Up Drill` → `Align` → `Put Back`
- **What it does**: The left hand picks up the drill and points the bit down at the crosshair on the board. It then sets the drill upright on its battery and releases it.
- **Good to know**: Hold the tip at the 55 mm gauge height above the board. Complete the alignment without touching or drilling the board.

---

<a id="proposal_02_spoon_ball"></a>

### Scoop a Golf Ball from a Bowl (`proposal_02_spoon_ball`)

[![Scoop a Golf Ball from a Bowl](images/tasks/proposal_02_spoon_ball.jpg)](images/tasks/proposal_02_spoon_ball.jpg)

- **Launch**: `revobench visualize --task proposal_02_spoon_ball`
- **DTCH**: `D2-T2-C1-H1`
- **Skills**: `Spoon, bowl and ball`
- **What it does** Pick up the spoon, scoop the golf ball out of the bowl and deliver it to the plate.
- **Good to know** The ball starts inside the bowl. Keep the spoon under it until delivery and avoid touching it with the hand.

---

<a id="proposal_03_pliers_nut"></a>

### Move a Nut with Pliers (`proposal_03_pliers_nut`)

[![Move a Nut with Pliers](images/tasks/proposal_03_pliers_nut.jpg)](images/tasks/proposal_03_pliers_nut.jpg)

- **Launch**: `revobench visualize --task proposal_03_pliers_nut`
- **DTCH**: `D3-T3-C1-H1`
- **Skills**: `Pliers and nut`
- **What it does** Squeeze the pliers around the nut, lift it from the table and release it inside the wooden box.
- **Good to know** Both jaws must support the nut during the carry. The nut must settle inside the box.

---

<a id="proposal_05_erase_board"></a>

### Erase Board (`proposal_05_erase_board`)

[![Erase Board](images/tasks/proposal_05_erase_board.jpg)](images/tasks/proposal_05_erase_board.jpg)

- **Launch**: `revobench visualize --task proposal_05_erase_board`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:28.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_05_erase_board.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Erase board`
- **What it does**: The left hand braces the chalkboard frame while the right picks up the eraser and wipes away the chalk below the header. Return the eraser to the table.
- **Good to know**: Only the moving, loaded felt footprint erases chalk. Cover at least 90% of the target, keep the felt within 15° of flat and leave the header intact.

---

<a id="proposal_07_turn_bread"></a>

### Turn Bread (`proposal_07_turn_bread`)

[![Turn Bread](images/tasks/proposal_07_turn_bread.jpg)](images/tasks/proposal_07_turn_bread.jpg)

- **Launch**: `revobench visualize --task proposal_07_turn_bread`
- **DTCH**: `D2-T3-C4-H2`
- [Download full task recording · 0:34.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_07_turn_bread.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Turn bread`
- **What it does**: The left fork braces the crust as the right spatula slides under the toast. Turn the slice 180°, guide it back to the center of the plate and put both utensils down.
- **Good to know**: Coordinate the fork and spatula throughout the turn. The plate can share the load, but the hands must never touch the toast.

---

<a id="proposal_100_balanced_tray_exchange"></a>

### Exchange Loads on a Tray (`proposal_100_balanced_tray_exchange`)

[![Exchange Loads on a Tray](images/tasks/proposal_100_balanced_tray_exchange.jpg)](images/tasks/proposal_100_balanced_tray_exchange.jpg)

- **Launch**: `revobench visualize --task proposal_100_balanced_tray_exchange`
- **DTCH**: `D2-T3-C4-H3`
- **Skills**: `Tray exchange`
- **What it does** Keep the tray aloft, temporarily move one can aside and swap the two cans.
- **Good to know** The verifier tracks tray tilt and movement of the can that is not being handled.

---

<a id="proposal_15_remote_regrasp"></a>

### Reorient a Remote in Hand (`proposal_15_remote_regrasp`)

[![Reorient a Remote in Hand](images/tasks/proposal_15_remote_regrasp.jpg)](images/tasks/proposal_15_remote_regrasp.jpg)

- **Launch**: `revobench visualize --task proposal_15_remote_regrasp`
- **DTCH**: `D4-T3-C1-H1`
- **Skills**: `Remote in hand`
- **What it does** Lift the remote, change finger contacts and rotate it in the right hand to point at the speaker.
- **Good to know** Keep the buttons facing up. The table, speaker and left hand cannot assist the rotation.

---

<a id="proposal_16_extract_brushpen"></a>

### Extract Brushpen (`proposal_16_extract_brushpen`)

[![Extract Brushpen](images/tasks/proposal_16_extract_brushpen.jpg)](images/tasks/proposal_16_extract_brushpen.jpg)

- **Launch**: `revobench visualize --task proposal_16_extract_brushpen`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:11.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_16_extract_brushpen.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Extract brushpen`
- **What it does**: The left hand steadies a hardcover book resting on the shaft of a calligraphy brushpen while the right hand grasps the exposed bamboo barrel, draws the brushpen smoothly along its axis without disturbing the book or pressing the bristles, and sets it down clear of the cover.
- **Good to know**: Native PhysX (480 Hz) bimanual skill with differentiated shaft/grip friction; verifies real initial book load, zero bristle contact, bounded book slip (≤20 mm) and lift (≤30 mm), final separation ≥20 mm, dorsal-up hand posture, and simultaneous bimanual RevoSim MT feedback (`Book + brushpen`).

---

<a id="proposal_21_separate_nested_cups"></a>

### Separate Nested Cups (`proposal_21_separate_nested_cups`)

[![Separate Nested Cups](images/tasks/proposal_21_separate_nested_cups.jpg)](images/tasks/proposal_21_separate_nested_cups.jpg)

- **Launch**: `revobench visualize --task proposal_21_separate_nested_cups`
- **DTCH**: `D2-T3-C3-H1`
- **Skills**: `Separate nested cups`
- **What it does** Brace the outer cup while the other hand pinches and lifts the inner cup. Set the cups down side by side.
- **Good to know** The outer cup must stay within 2 cm of its initial height and horizontal position. Both cups must settle upright.

---

<a id="proposal_24_pack_tetris"></a>

### Pack Tetris (`proposal_24_pack_tetris`)

[![Pack Tetris](images/tasks/proposal_24_pack_tetris.jpg)](images/tasks/proposal_24_pack_tetris.jpg)

- **Launch**: `revobench visualize --task proposal_24_pack_tetris`
- **DTCH**: `D2-T2-C2-H2`
- [Download full task recording · 0:34.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_24_pack_tetris.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pack pieces`
- **What it does**: Both hands take turns lifting four wooden polyomino blocks (Z, T, L, I) by their chamfered sidewalls, rotating each piece in midair to match its marked outline in the walnut tray, and releasing them cleanly without mutual collisions.
- **Good to know**: Native PhysX (480 Hz) bimanual packing skill with zero top handles; verifies real midair lift and rotation for every piece, final placement within 3 mm and 5°, full 2 s released tray stability, natural overhand posture, and 5-finger RevoSim MT feedback (`T + I  /  Z + L`).

---

<a id="proposal_27_reindex_tubes"></a>

### Reindex Tubes (`proposal_27_reindex_tubes`)

[![Reindex Tubes](images/tasks/proposal_27_reindex_tubes.jpg)](images/tasks/proposal_27_reindex_tubes.jpg)

- **Launch**: `revobench visualize --task proposal_27_reindex_tubes`
- **DTCH**: `D1-T2-C1-H3`
- [Download full task recording · 0:27.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_27_reindex_tubes.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Swap tubes`
- **What it does**: Using the empty fourth bore of a walnut laboratory rack as a buffer, the right hand exchanges the red and blue graduated glass sample tubes in three vertical extract-transfer-insert steps while leaving the middle amber witness tube untouched.
- **Good to know**: Native PhysX (480 Hz) precision insertion skill with differentiated upper-barrel grip and lower-bore slide friction; verifies full vertical clearance before lateral motion, high over-tube transfer clearance, minimal rack/witness drift, upright seating (≤10°), and 3-finger RevoSim MT feedback (`Sample tubes`).

---

<a id="proposal_28_extract_l_piece"></a>

### Extract L Piece (`proposal_28_extract_l_piece`)

[![Extract L Piece](images/tasks/proposal_28_extract_l_piece.jpg)](images/tasks/proposal_28_extract_l_piece.jpg)

- **Launch**: `revobench visualize --task proposal_28_extract_l_piece`
- **DTCH**: `D2-T1-C1-H1`
- [Download full task recording · 0:16.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_28_extract_l_piece.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Turn through gap`
- **What it does**: The right hand grasps a chamfered wooden L-shaped block from above, feeds its long arm at low height into the narrow throat formed by a hardcover book and a tea tin, rotates smoothly in the gap to clear the trailing foot without passing over the obstacles, and places it flat in the target zone.
- **Good to know**: Native PhysX (480 Hz) constrained-passage skill using scanned book and tea-tin meshes; verifies that the real mesh throat blocks straight pushes, low clearance (≤30 mm and below the book top), >30° in-gap rotation, zero obstacle collision, bounded obstacle shift (≤10 mm), and 5-finger RevoSim MT feedback (`L piece`).

---

<a id="proposal_31_bottom_book"></a>

### Extract Bottom Book (`proposal_31_bottom_book`)

[![Extract Bottom Book](images/tasks/proposal_31_bottom_book.jpg)](images/tasks/proposal_31_bottom_book.jpg)

- **Launch**: `revobench visualize --task proposal_31_bottom_book`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:15.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_31_bottom_book.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Unload and pull`
- **What it does**: The left hand grips the opposing edges of a hardcover notebook carrying a free vintage alarm clock and lifts them slightly off the bottom book, while the right hand presses the exposed book cover to slide it completely clear before the left hand gently sets the notebook-and-clock stack onto the desk.
- **Good to know**: Native PhysX (480 Hz) three-body stack skill with real scanned book, notebook, and alarm clock; verifies zero robot-clock contact, bounded clock relative shift (≤20 mm) and tilt (≤15°), clean horizontal extraction and 2 s hands-free rest, plus 4-finger dual-hand RevoSim MT feedback (`Notebook + book`).

---

<a id="proposal_33_battery_gap"></a>

### Retrieve a Battery from a Gap (`proposal_33_battery_gap`)

[![Retrieve a Battery from a Gap](images/tasks/proposal_33_battery_gap.jpg)](images/tasks/proposal_33_battery_gap.jpg)

- **Launch**: `revobench visualize --task proposal_33_battery_gap`
- **DTCH**: `D1-T2-C1-H1`
- **Skills**: `Battery in the gap`
- **What it does** Draw the battery out from between two cans, pinch it with the finger pads and place it at the target.
- **Good to know** Each can may move at most 1 cm. The final battery position must be within 1 cm of the target.

---

<a id="proposal_38_two_bottles_one_grasp"></a>

### Two Bottles One Grasp (`proposal_38_two_bottles_one_grasp`)

[![Two Bottles One Grasp](images/tasks/proposal_38_two_bottles_one_grasp.jpg)](images/tasks/proposal_38_two_bottles_one_grasp.jpg)

- **Launch**: `revobench visualize --task proposal_38_two_bottles_one_grasp`
- **DTCH**: `D3-T2-C1-H1`
- [Download full task recording · 0:15.2](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_38_two_bottles_one_grasp.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Move both bottles`
- **What it does**: Using the right hand alone, the thumb opposes the middle and ring fingers across a scanned perfume bottle and hydrating-oil bottle simultaneously, lifting both upright in a single grasp, transporting them across the table, and setting both upright inside the concave ceramic plate well.
- **Good to know**: Native PhysX (480 Hz) single-hand multi-object grasp with zero left-hand contact; verifies continuous inter-bottle compression, ≥30 mm shared lift and ≥200 mm transport, upright independent plate-base support for 2 s, natural overhead posture, and simultaneous 3-finger RevoSim MT feedback (`Perfume + oil`).

---

<a id="proposal_39_handoff_dumbbell"></a>

### Dumbbell Handover (`proposal_39_handoff_dumbbell`)

[![Dumbbell Handover](images/tasks/proposal_39_handoff_dumbbell.jpg)](images/tasks/proposal_39_handoff_dumbbell.jpg)

- **Launch**: `revobench visualize --task proposal_39_handoff_dumbbell`
- **DTCH**: `D2-T3-C3-H2`
- **Skills**: `Hand over a dumbbell`
- **What it does** Pass a dumbbell from the right hand to the left and set it down level on the coaster.
- **Good to know** The load must stay at least 5 cm above the table through the transfer. The release may cause at most 1 cm of drop.

---

<a id="proposal_40_hat_brim"></a>

### Hat Brim Handover (`proposal_40_hat_brim`)

[![Hat Brim Handover](images/tasks/proposal_40_hat_brim.jpg)](images/tasks/proposal_40_hat_brim.jpg)

- **Launch**: `revobench visualize --task proposal_40_hat_brim`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:14.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_40_hat_brim.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Regrip and turn`
- **What it does**: The left hand lifts the cap by the visor. The right wraps around the crown, takes the load in midair and turns the cap upright beside the notebook.
- **Good to know**: Both hands must support the cap together for at least 0.2 seconds. The right hand finishes the turn alone, keeping the cap clear of the notebook.

---

<a id="proposal_43_roll_and_catch"></a>

### Roll and Catch (`proposal_43_roll_and_catch`)

[![Roll and Catch](images/tasks/proposal_43_roll_and_catch.jpg)](images/tasks/proposal_43_roll_and_catch.jpg)

- **Launch**: `revobench visualize --task proposal_43_roll_and_catch`
- **DTCH**: `D2-T2-C3-H2`
- [Download full task recording · 0:18.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_43_roll_and_catch.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Roll and catch`
- **What it does**: The right hand pushes a baseball so it rolls across the table past the tissue box. The open left hand stops the ball, grasps it once it is still, lifts it and sets it gently back on the table.
- **Good to know**: The ball must roll freely for at least 150 mm between hands and travel no more than 50 mm beyond the receiving zone. The 480 Hz PhysX checks also track slip, the stop before pickup and any contact with the tissue box. The RevoSim MT target is `Baseball`.

---

<a id="proposal_50_stamp_notebook"></a>

### Stamp Notebook (`proposal_50_stamp_notebook`)

[![Stamp Notebook](images/tasks/proposal_50_stamp_notebook.jpg)](images/tasks/proposal_50_stamp_notebook.jpg)

- **Launch**: `revobench visualize --task proposal_50_stamp_notebook`
- **DTCH**: `D2-T2-C1-H2`
- [Download full task recording · 0:19.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_50_stamp_notebook.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Stamp notebook`
- **What it does**: The right hand aligns the stamp with each of two frames on an open notebook page. Press the die flat, lift it clear between the frames and return the stamp upright to the desk.
- **Good to know**: Loaded die contact leaves a directional ink mark. Hold each impression for 0.3–0.8 seconds and limit slip to 2 mm.

---

<a id="proposal_52_two_tools_apple"></a>

### Two Tools Apple (`proposal_52_two_tools_apple`)

[![Two Tools Apple](images/tasks/proposal_52_two_tools_apple.jpg)](images/tasks/proposal_52_two_tools_apple.jpg)

- **Launch**: `revobench visualize --task proposal_52_two_tools_apple`
- **DTCH**: `D2-T3-C4-H2`
- [Download full task recording · 0:26.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_52_two_tools_apple.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Transfer apple`
- **What it does**: The left hand holds a serving spoon and the right hand holds a spatula to cradle a scanned red apple from underneath and the side, lifting it ≥30 mm and transferring it ≥150 mm into a concave ceramic plate without ever touching the apple with the hands before returning both utensils to the desk.
- **Good to know**: Native PhysX (480 Hz) bimanual tool-collaboration skill with scanned apple and concave plate; verifies continuous dual-tool support throughout elevated transfer, zero robot-apple contact, 2 s settled rest inside the plate well, natural overhead posture, and synchronized dual-hand RevoSim MT feedback (`Spoon + spatula`).

---

<a id="proposal_55_roller_sponge"></a>

### Roller Sponge (`proposal_55_roller_sponge`)

[![Roller Sponge](images/tasks/proposal_55_roller_sponge.jpg)](images/tasks/proposal_55_roller_sponge.jpg)

- **Launch**: `revobench visualize --task proposal_55_roller_sponge`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:20.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_55_roller_sponge.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Roll over sponge`
- **What it does**: Both hands grasp the ends of a rigid rolling pin and roll it across the sponge and back. Lift the pin clear and set it on the desk.
- **Good to know**: The sponge surface follows 23 independently sprung strips as they compress and rebound. Roll under load over at least 80% of the span in each direction.

---

<a id="proposal_58_wipe_plate_faces"></a>

### Wipe Plate Faces (`proposal_58_wipe_plate_faces`)

[![Wipe Plate Faces](images/tasks/proposal_58_wipe_plate_faces.jpg)](images/tasks/proposal_58_wipe_plate_faces.jpg)

- **Launch**: `revobench visualize --task proposal_58_wipe_plate_faces`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:39.2](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_58_wipe_plate_faces.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Wipe both faces`
- **What it does**: The left hand directly pinches the rim of a scanned ceramic plate with no auxiliary handle while the right hand holds a scanned kitchen sponge to scrub three zones on the inner face, then tilts and flips the suspended plate in midair to wipe three zones on the outer bottom face before setting both upright on the desk.
- **Good to know**: Native PhysX (480 Hz) handleless bimanual dish-washing skill; verifies continuous fingertip rim support across all airborne substeps, zero table strikes, 6/6 back-and-forth loaded wipe zones across inner and outer faces, 2 s upright hands-free rest, and dual-hand RevoSim MT feedback (`Plate and sponge`).

---

<a id="proposal_63_ball_plate_level"></a>

### Ball Plate Level (`proposal_63_ball_plate_level`)

[![Ball Plate Level](images/tasks/proposal_63_ball_plate_level.jpg)](images/tasks/proposal_63_ball_plate_level.jpg)

- **Launch**: `revobench visualize --task proposal_63_ball_plate_level`
- **DTCH**: `D2-T3-C4-H1`
- [Download full task recording · 0:18.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_63_ball_plate_level.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Carry the plate`
- **What it does**: Both hands grip opposite edges of a ceramic plate and carry it level to a spot beside the coaster. The golf ball is free to roll, and neither hand may touch it.
- **Good to know**: The plate must clear the table by at least 40 mm during a horizontal carry of at least 200 mm. The ball’s horizontal offset from the plate center must not exceed 50% of the effective radius. The 480 Hz PhysX checks include a two-second rest after set-down. The RevoSim MT target is `Plate rim`.

---

<a id="proposal_65_book_ramp_ball"></a>

### Book Ramp Ball (`proposal_65_book_ramp_ball`)

[![Book Ramp Ball](images/tasks/proposal_65_book_ramp_ball.jpg)](images/tasks/proposal_65_book_ramp_ball.jpg)

- **Launch**: `revobench visualize --task proposal_65_book_ramp_ball`
- **DTCH**: `D2-T2-C2-H2`
- [Download full task recording · 0:20.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_65_book_ramp_ball.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Build ramp and roll`
- **What it does**: The left hand lifts a scanned hardcover book and props one edge onto a soup can to form a freestanding inclined ramp facing a tray, then the right hand places and releases a free golf ball at the upper edge so gravity rolls it down the ramp into the tray.
- **Good to know**: Native PhysX (480 Hz) tool-construction and gravity-rolling skill with four scanned objects; verifies freestanding ramp stability without hand support, hands-free gravity rolling down the incline into the tray well, 2 s post-release rest, natural hand posture, and synchronized RevoSim MT feedback (`Book + golf ball`).

---

<a id="proposal_68_invert_bowl_plate"></a>

### Invert a Covered Bowl (`proposal_68_invert_bowl_plate`)

[![Invert a Covered Bowl](images/tasks/proposal_68_invert_bowl_plate.jpg)](images/tasks/proposal_68_invert_bowl_plate.jpg)

- **Launch**: `revobench visualize --task proposal_68_invert_bowl_plate`
- **DTCH**: `D2-T3-C4-H2`
- **Skills**: `Bowl and cover plate`
- **What it does** Cover the bowl with the plate. Turn them over together, then lift the bowl away to expose the ball.
- **Good to know** The ball must stay enclosed through the turn and settle on the plate afterward.

---

<a id="proposal_71_meter_dice_cup"></a>

### Meter Dice Cup (`proposal_71_meter_dice_cup`)

[![Meter Dice Cup](images/tasks/proposal_71_meter_dice_cup.jpg)](images/tasks/proposal_71_meter_dice_cup.jpg)

- **Launch**: `revobench visualize --task proposal_71_meter_dice_cup`
- **DTCH**: `D2-T3-C2-H2`
- [Download full task recording · 0:43.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_71_meter_dice_cup.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pour one at a time`
- **What it does**: The right hand loads three scanned dice one by one into a hollow measuring cup, then the left hand lifts the loaded cup over a red plate and meters out the three dice one at a time via controlled tilt-and-recovery cycles before setting the cup upright back on the desk.
- **Good to know**: Native PhysX (480 Hz) bimanual loading and single-item pouring skill with real hollow cup scans; verifies sequential loading, single-die rim exits separated by ≥0.3 s with sustained cup-and-wrist tilt recovery pauses, zero finger entry into the cup bore, 2 s upright rest, and RevoSim MT feedback (`Cup + dice`).

---

<a id="proposal_72_cup_to_cup_ball"></a>

### Cup to Cup Ball (`proposal_72_cup_to_cup_ball`)

[![Cup to Cup Ball](images/tasks/proposal_72_cup_to_cup_ball.jpg)](images/tasks/proposal_72_cup_to_cup_ball.jpg)

- **Launch**: `revobench visualize --task proposal_72_cup_to_cup_ball`
- **DTCH**: `D2-T2-C3-H2`
- [Download full task recording · 0:19.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_72_cup_to_cup_ball.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pour golf ball`
- **What it does**: Both hands directly grasp the outer walls of two real hollow cups—a blue source cup containing a free golf ball and an empty orange receiver cup—lift both clear of the desk, bring the rims close together, pour the ball cleanly from the blue cup into the orange cup, and set both upright back down.
- **Good to know**: Native PhysX (480 Hz) handleless bimanual aerial pouring skill; verifies zero ball-robot, ball-table, and cup-cup contacts, rim-to-rim transfer gap <30 mm, continuous dual-cup elevation and rolling exit, 2 s settled rest with the ball on the orange cup floor, and simultaneous dual-hand RevoSim MT feedback (`Blue + orange cups`).

---

<a id="proposal_75_can_pyramid"></a>

### Can Pyramid (`proposal_75_can_pyramid`)

[![Can Pyramid](images/tasks/proposal_75_can_pyramid.jpg)](images/tasks/proposal_75_can_pyramid.jpg)

- **Launch**: `revobench visualize --task proposal_75_can_pyramid`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 0:25.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_75_can_pyramid.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Stack cans`
- **What it does**: Places two scanned soup cans side by side horizontally on the desk as a base row, then lifts and seats the third horizontal can into the saddle formed between them to build a freestanding 2+1 pyramid.
- **Good to know**: Native PhysX (480 Hz) free-cylinder stacking skill on the flat desk with zero stoppers or grooves; verifies simultaneous upward load from both base cans, zero upper-can desk contact, axial alignment within <10°, 3.0 s freestanding post-release hold, and synchronized RevoSim MT feedback (`Soup cans`).

---

<a id="proposal_76_utensil_safe_handover"></a>

### Utensil Safe Handover (`proposal_76_utensil_safe_handover`)

[![Utensil Safe Handover](images/tasks/proposal_76_utensil_safe_handover.jpg)](images/tasks/proposal_76_utensil_safe_handover.jpg)

- **Launch**: `revobench visualize --task proposal_76_utensil_safe_handover`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:18.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_76_utensil_safe_handover.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Hand over knife safely`
- **What it does**: The right hand lifts a rosewood-handled knife strictly by its handle and offers the handle end to the left hand; the left hand establishes a firm opposing grip on the handle before the right hand releases, then places the knife safely inside a scanned tray with the tip pointing inward.
- **Good to know**: Native PhysX (480 Hz) safety-critical bimanual handover skill; verifies zero blade or tip contact across all 66 robot links, continuous mid-air dual-hand handle overlap (~0.95 s), blade-inward tray seating with 2 s hands-free rest, natural posture, and simultaneous dual-hand RevoSim MT feedback (`Knife handle`).

---

<a id="proposal_88_edge_plate_retrieve"></a>

### Retrieve a Plate at the Table Edge (`proposal_88_edge_plate_retrieve`)

[![Retrieve a Plate at the Table Edge](images/tasks/proposal_88_edge_plate_retrieve.jpg)](images/tasks/proposal_88_edge_plate_retrieve.jpg)

- **Launch**: `revobench visualize --task proposal_88_edge_plate_retrieve`
- **DTCH**: `D4-T3-C1-H2`
- **Skills**: `Edge plate rim`
- **What it does** Slide the rim beyond the tabletop. Reach under it from outside the edge, pinch, lift and return the plate.
- **Good to know** Keep the center of mass over the table until the pinch is secure. Avoid the mug.

---

<a id="proposal_91_loaded_skillet_support"></a>

### Loaded Skillet Support (`proposal_91_loaded_skillet_support`)

[![Loaded Skillet Support](images/tasks/proposal_91_loaded_skillet_support.jpg)](images/tasks/proposal_91_loaded_skillet_support.jpg)

- **Launch**: `revobench visualize --task proposal_91_loaded_skillet_support`
- **DTCH**: `D2-T3-C3-H1`
- [Download full task recording · 0:17.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_91_loaded_skillet_support.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Move loaded skillet`
- **What it does**: The right hand grips the handle while the left supports the lower outside of the skillet. Together they carry the skillet and its loose lemon to a stone coaster and release only after the coaster takes the load.
- **Good to know**: Both hands must support the skillet during a horizontal carry of at least 200 mm. Maximum tilt is 3°. The lemon must stay within the central half-radius of the skillet without touching the robot or table. PhysX runs at 480 Hz and checks for two seconds of rest. The RevoSim MT target is `Skillet`.

---

<a id="pull_jenga_block"></a>

### Pull Jenga Block (`pull_jenga_block`)

[![Pull Jenga Block](images/tasks/pull_jenga_block.jpg)](images/tasks/pull_jenga_block.jpg)

- **Launch**: `revobench visualize --task pull_jenga_block`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:39.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/pull_jenga_block.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Probe` → `Extract` → `Stack`
- **What it does**: The right index tests the fourth row for a sliding block. The left hand draws it out in two grips and stands it on the table, then regrasps it and balances it upright on the tower.
- **Good to know**: The probe uses resistance and displacement. The default scene uses `b_3_1`. Programmatic sessions can select `b_3_0` or use a seed. Keep the tower stable through both regrips.

---

<a id="putt_golf_ball"></a>

### Putt Golf Ball (`putt_golf_ball`)

[![Putt Golf Ball](images/tasks/putt_golf_ball.jpg)](images/tasks/putt_golf_ball.jpg)

- **Launch**: `revobench visualize --task putt_golf_ball`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:15.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/putt_golf_ball.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Bimanual golf putt`
- **What it does**: Approaches a free-standing putter on a raised floor-standing indoor green, seats both hands along the palm lifeline with straight thumbs down the flat paddle front, lifts the sole clear, and executes a pendulum putt that rolls the golf ball cleanly into the recessed cup.
- **Good to know**: Free 6-DoF putter and dimpled golf ball with 68-prism recessed cup; verifies natural wrist alignment, single clean strike, pure free rolling into the cup, and a 2 s hands-free rest.

---

<a id="rotate_knob"></a>

### Rotate Knob (`rotate_knob`)

[![Rotate Knob](images/tasks/rotate_knob.jpg)](images/tasks/rotate_knob.jpg)

- **Launch**: `revobench visualize --task rotate_knob`
- **DTCH**: `D2-T3-C1-H1`
- [Download full task recording · 0:15.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/rotate_knob.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Turn Knob`
- **What it does**: The left hand grips the spring-loaded knob with all five pads, turns it to 35° and lets go.
- **Good to know**: Keep the grip loaded through the turn. Once the fingers clear the knob, its spring must return it to zero.

---

<a id="rotate_tube_cap"></a>

### Turn and Return a Tube Cap (`rotate_tube_cap`)

[![Turn and Return a Tube Cap](images/tasks/rotate_tube_cap.jpg)](images/tasks/rotate_tube_cap.jpg)

- **Launch**: `revobench visualize --task rotate_tube_cap`
- **DTCH**: `D2-T2-C3-H1`
- **Skills**: `Rotate and return cap`
- **What it does** Brace the tube, turn the cap to the target angle relative to the body, then rotate it back.
- **Good to know** The angle tolerance is 5 degrees. Keep the body within 10 mm of its starting point and hold the return for half a second.

---

<a id="screwdriving"></a>

### Ratchet Screwdriving (`screwdriving`)

[![Ratchet Screwdriving](images/tasks/screwdriving.jpg)](images/tasks/screwdriving.jpg)

- **Launch**: `revobench visualize --task screwdriving`
- **DTCH**: `D2-T3-C1-H1`
- **Skills**: `Tighten a screw with a manual ratchet`
- **What it does** Grasp the ratchet, engage the hex socket and alternate drive and return strokes before withdrawing the tool.
- **Good to know** The checks distinguish shaft rotation from handle motion and limit reverse slip on the return stroke.

---

<a id="slide_utility_knife"></a>

### Slide Utility Knife (`slide_utility_knife`)

[![Slide Utility Knife](images/tasks/slide_utility_knife.jpg)](images/tasks/slide_utility_knife.jpg)

- **Launch**: `revobench visualize --task slide_utility_knife`
- **DTCH**: `D3-T2-C3-H1`
- [Download full task recording · 0:11.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/slide_utility_knife.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Extend and Retract`
- **What it does**: The left hand steadies the utility knife on the table while the right thumb pushes the slider to extend the blade, then pulls it back to retract it.
- **Good to know**: The blade must reach at least 80% of the 80 mm rail travel and return to at most 10% extension. The 480 Hz PhysX checks require the right thumb pad to maintain contact with the slider throughout the stroke. The RevoSim MT target is `Grip + slider`.

---

<a id="solve_burr_puzzle"></a>

### Solve Burr Puzzle (`solve_burr_puzzle`)

[![Solve Burr Puzzle](images/tasks/solve_burr_puzzle.jpg)](images/tasks/solve_burr_puzzle.jpg)

- **Launch**: `revobench visualize --task solve_burr_puzzle`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:51.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/solve_burr_puzzle.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Brace` → `Pull Key` → `Park Key` → `Lift Post`
- **What it does**: Removes the two interlocking pieces from a six-piece burr puzzle. The robot slides the horizontal key bar into the long tray slot, then lifts the vertical locking post into the square tray socket.
- **Good to know**: The task ends with both locking pieces in their own tray slots. The other four bars must stay assembled as a stable core throughout the extraction.

---

<a id="solve_hanoi"></a>

### Tower of Hanoi (`solve_hanoi`)

[![Tower of Hanoi](images/tasks/solve_hanoi.jpg)](images/tasks/solve_hanoi.jpg)

- **Launch**: `revobench visualize --task solve_hanoi`
- **DTCH**: `D1-T2-C2-H4`
- **Skills**: `Solve Hanoi`
- **What it does** Move the three rings from the left post to the right using the center post as a buffer.
- **Good to know** Move only the top ring of a stack. Never place a larger ring on a smaller one.

---

<a id="sop_lab_pipetting"></a>

### SOP Lab Pipetting (`sop_lab_pipetting`)

[![SOP Lab Pipetting](images/tasks/sop_lab_pipetting.jpg)](images/tasks/sop_lab_pipetting.jpg)

- **Launch**: `revobench visualize --task sop_lab_pipetting`
- **DTCH**: `D3-T2-C1-H2`
- [Download full task recording · 0:31.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/sop_lab_pipetting.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Pick Up` → `Press` → `Dock`
- **What it does**: The right hand lifts the micropipette from its stand. **Press** runs two dry strokes, first at the reagent vial mouth and then about 6 mm above the capped sample tube. **Dock** returns the tool upright.
- **Good to know**: Four fingers hold the body while the thumb depresses the plunger. Check full spring return after each stroke and avoid contact with the labware. No liquid is simulated.

---

<a id="sop_module_repair"></a>

### Replace and Retest a Module (`sop_module_repair`)

[![Replace and Retest a Module](images/tasks/sop_module_repair.jpg)](images/tasks/sop_module_repair.jpg)

- **Launch**: `revobench visualize --task sop_module_repair`
- **DTCH**: `D3-T3-C3-H4`
- **Skills**: `SOP module repair`
- **What it does** Unscrew the cover, park it, exchange the faulty module with tweezers, refit the cover and press the test button.
- **Good to know** Check the status indicator after the test and return both tools to their racks.

---

<a id="sop_qc_packaging"></a>

### Scan, Stamp and Dispatch a Parcel (`sop_qc_packaging`)

[![Scan, Stamp and Dispatch a Parcel](images/tasks/sop_qc_packaging.jpg)](images/tasks/sop_qc_packaging.jpg)

- **Launch**: `revobench visualize --task sop_qc_packaging`
- **DTCH**: `D3-T2-C3-H3`
- **Skills**: `Scan, stamp and dispatch a parcel`
- **What it does** Pack the product and card, scan the label, stamp the card, return the tools, close the box and move it to dispatch.
- **Good to know** The bundled motion passed 3 of 8 workflow checks in its recorded run. Scanning, stamping, sequence, tool return and dispatch failed. The run also failed collision checks.

---

<a id="stack_blocks"></a>

### Stack Blocks (`stack_blocks`)

[![Stack Blocks](images/tasks/stack_blocks.jpg)](images/tasks/stack_blocks.jpg)

- **Launch**: `revobench visualize --task stack_blocks`
- **DTCH**: `D1-T2-C1-H2`
- [Download full task recording · 0:22.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/stack_blocks.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Stack Cylinder` → `Stack Cube`
- **What it does**: The right hand lifts a horizontal walnut cylinder, turns it upright without regrasping and stands it on the maple base. It then places the beech cube on top.
- **Good to know**: Use the painted marks to align the stack. After release, check centering within 2 mm and yaw within 3°. The tactile target switches from `object_2_primitive_cylinder` to `object_1_primitive_cube`.

---

<a id="swap_dslr_lens"></a>

### Swap DSLR Lens (`swap_dslr_lens`)

[![Swap DSLR Lens](images/tasks/swap_dslr_lens.jpg)](images/tasks/swap_dslr_lens.jpg)

- **Launch**: `revobench visualize --task swap_dslr_lens`
- **DTCH**: `D2-T3-C3-H3`
- [Download full task recording · 0:38.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/swap_dslr_lens.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Remove 50mm` → `Mount 85mm`
- **What it does**: Braces the DSLR body with the left hand while the right hand twists off the 50 mm lens and parks it in its cradle, then picks up, aligns, and locks the 85 mm lens onto the bayonet mount.
- **Good to know**: Two-step bimanual PhysX bayonet-mount skill with dual-target tactile tracking (`Camera + 50mm` → `Camera + 85mm`).

---

<a id="tie_cow_hitch"></a>

### Tie Cow Hitch (`tie_cow_hitch`)

[![Tie Cow Hitch](images/tasks/tie_cow_hitch.jpg)](images/tasks/tie_cow_hitch.jpg)

- **Launch**: `revobench visualize --task tie_cow_hitch`
- **DTCH**: `D2-T3-C4-H3`
- [Download full task recording · 0:38.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/tie_cow_hitch.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Tie cow hitch`
- **What it does**: Starts with a 10 mm braided rope draped over a wooden rail. The hands open the bight, pass both tails through together, change grips and cinch the hitch against the rail.
- **Good to know**: Passive D6 joints connect 60 rope segments. The verifier checks that each tail passes through once in the correct direction and the knot holds for 8 seconds after release. Separate downward pulls test equal and uneven loads on the two tails.

---

<a id="tray_carry"></a>

### Carry a Loaded Tray (`tray_carry`)

[![Carry a Loaded Tray](images/tasks/tray_carry.jpg)](images/tasks/tray_carry.jpg)

- **Launch**: `revobench visualize --task tray_carry`
- **DTCH**: `D2-T3-C3-H1`
- **Skills**: `Tray and food`
- **What it does** Lift the tray with both hands, keep the food level during transport and lower the tray at the target.
- **Good to know** During the hold, the tray must tilt less than 5 degrees and the food must drift less than 25 mm across it.

---

<a id="type_text"></a>

### Type Text (`type_text`)

[![Type Text](images/tasks/type_text.jpg)](images/tasks/type_text.jpg)

- **Launch**: `revobench visualize --task type_text`
- **DTCH**: `D1-T2-C2-H2`
- [Download full task recording · 0:15.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/type_text.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Text field` → `Type`
- **What it does**: Enter text and select **Type**. Both index fingers operate the 61 spring-loaded keys, and the monitor displays the characters produced by the physical presses.
- **Good to know**: Shift combinations produce capitals and symbols. For other Unicode characters the robot presses Fn, enters the hexadecimal code and confirms with Enter.

---

<a id="unroll_bamboo_mat"></a>

### Unroll Bamboo Mat (`unroll_bamboo_mat`)

[![Unroll Bamboo Mat](images/tasks/unroll_bamboo_mat.jpg)](images/tasks/unroll_bamboo_mat.jpg)

- **Launch**: `revobench visualize --task unroll_bamboo_mat`
- **DTCH**: `D2-T3-C3-H2`
- [Download full task recording · 0:16.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/unroll_bamboo_mat.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Unroll bamboo mat`
- **What it does**: Unrolls a 42-slat articulated bamboo mat (41 passive revolute hinges) across the table using two distinct loaded bimanual pushes: the first push lays the near half flat while leaving a stable coiled residual roll, and a second repositioned push finishes flattening all 42 slats.
- **Good to know**: Verified with a single-push control showing the residual roll does not self-unroll without the second physical stroke, plus live multi-finger RevoSim MT slat contact imprints.

---

<a id="wooden_labyrinth"></a>

### Wooden Labyrinth (`wooden_labyrinth`)

[![Wooden Labyrinth](images/tasks/wooden_labyrinth.jpg)](images/tasks/wooden_labyrinth.jpg)

- **Launch**: `revobench visualize --task wooden_labyrinth`
- **DTCH**: `D2-T3-C4-H2`
- [Download full task recording · 0:41.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/wooden_labyrinth.mp4) · [All 76 viewer recordings](TASK_VIDEOS.md#viewer-skills)
- **Skills**: `Lift Board` → `Guide Marble` → `Set Down`
- **What it does**: Lifts the wooden labyrinth board with both hands, tilts it smoothly along roll and pitch to guide the steel marble through the maze to the goal, and lowers the board back onto the table.
- **Good to know**: Three-step bimanual PhysX continuous balancing skill driven by real marble-and-wall contact dynamics.
