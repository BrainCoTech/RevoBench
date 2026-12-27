# RevoBench 任务与技能总览

[English](TASKS.md) | **简体中文** · [← 返回 README](../README.zh-CN.md)

RevoBench 当前共内置 **74 个 Isaac Sim 交互式场景**，每个场景均配有内置 **Skills**，并支持头部/双腕相机与 RevoSim MT 实时触觉反馈。各任务的能力编码见[任务能力分类与 DTCH 评分规范](TASK_TAXONOMY.md)。

> **使用说明**：运行 `revobench visualize --task <task_id>`，或在查看器右侧按字母排序的 **Scene** 下拉菜单中选择场景。多步技能会在上一步成功后自动启用下一步按钮；支持 **Run All** / **Finish All** 的场景可一键连续完成或中途续跑。随时可用鼠标 **Direct Control** 接管，或点击 **Reset** 恢复初始布局。除 `beanbag_toss` 由 MuJoCo 以 480 Hz 求解接触并在 Isaac Sim 中显示外，其余所有场景均在本地 Isaac Sim 5.1.0 PhysX 中运行。

## 任务索引

| # | 任务 | Task ID | DTCH | Skills |
| ---: | --- | --- | --- | --- |
| 1 | [三工位装配 · Assembly Bench](#assembly_bench) | `assembly_bench` | `D3-T3-C2-H2` | `Thread Nut`、`Mesh Gear`、`Insert Plug`（可任意顺序） |
| 2 | [夹面包 · Bakery Tongs](#bakery_tongs) | `bakery_tongs` | `D3-T2-C1-H2` | `Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs` |
| 3 | [双手沙包抛接 · Beanbag Toss](#beanbag_toss) | `beanbag_toss` | `D2-T3-C4-H2` | `Continuous Toss`、`Left → Right`、`Right → Left`、`Pick Up L`、`Pick Up R` |
| 4 | [夹馒头称重 · Bun Weighing](#bun_weighing) | `bun_weighing` | `D3-T2-C1-H2` | `Target (g)`（`12` / `24` / `36` / `50`）→ `Execute`、`Add One`、`Remove One` |
| 5 | [双手端铸铁锅 · Carry Dutch Oven](#carry_dutch_oven) | `carry_dutch_oven` | `D2-T2-C3-H1` | `Carry Pot` |
| 6 | [拧咖啡机手柄 · Coffee Handle Turn](#coffee_handle_turn) | `coffee_handle_turn` | `D1-T2-C1-H1` | `Turn Handle` → `Return Handle` |
| 7 | [指背翻币与双手抛接 · Coin Roll](#coin_roll) | `coin_roll` | `D4-T3-C4-H2` | `Left Hand` / `Right Hand` + `Roll Left`、`Roll Right`、`Toss to L`、`Toss to R` |
| 8 | [单手魔方还原 · Cube · Single Hand](#cube_reorient) | `cube_reorient` | `D4-T3-C1-H4` | `Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve` |
| 9 | [杯子挂架 · Cup Hang](#cup_hang) | `cup_hang` | `D2-T2-C1-H1` | `Hang Cup` |
| 10 | [刷杯子内侧 · Scrub Cup Interior](#daily_tabletop_scrub_cup_interior) | `daily_tabletop_scrub_cup_interior` | `D2-T3-C3-H2` | `Scrub cup interior` |
| 11 | [桌面扫垃圾入簸箕 · Sweep Waste Into Dustpan](#daily_tabletop_sweep_waste_into_dustpan) | `daily_tabletop_sweep_waste_into_dustpan` | `D2-T3-C3-H2` | `Sweep into Pan` |
| 12 | [双手拧开塑料瓶盖 · Unscrew Bottle Cap](#daily_tabletop_unscrew_bottle_cap) | `daily_tabletop_unscrew_bottle_cap` | `D2-T3-C3-H2` | `Unscrew bottle cap` |
| 13 | [合书并整理书架 · Desk Books](#desk_books) | `desk_books` | `D1-T2-C3-H2` | `Run All` / `Finish All` 或 `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine` |
| 14 | [收纳茶具并挂杯 · Desk Cup](#desk_cup) | `desk_cup` | `D2-T2-C1-H2` | `Run All` / `Finish All` 或 `Store Scoop` → `Remove Lid` → `Hang Cup` |
| 15 | [开抽屉收纳文具 · Desk Drawer](#desk_drawer) | `desk_drawer` | `D1-T2-C2-H2` | `Run All` / `Finish All` 或 `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer` |
| 16 | [折眼镜并入盒 · Desk Glasses](#desk_glasses) | `desk_glasses` | `D1-T2-C3-H2` | `Run All` / `Finish All` 或 `Fold Temples` → `Store Glasses` |
| 17 | [桌面整理并关灯 · Desk Organization](#desk_organization) | `desk_organization` | `D1-T2-C2-H2` | `Run All` / `Finish All` 或 `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off` |
| 18 | [盖笔帽并分类插笔 · Desk Pens](#desk_pens) | `desk_pens` | `D1-T2-C3-H2` | `Run All` / `Finish All` 或 `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen` |
| 19 | [DJ 打碟 · DJ Turntable](#dj_turntable) | `dj_turntable` | `D1-T2-C2-H2` | `DJ Set` |
| 20 | [双手骰子翻面 · Double Dice Reorient](#double_dice_reorient) | `double_dice_reorient` | `D4-T3-C2-H1` | `Left`（`1`–`6`）、`Right`（`1`–`6`）→ `Turn` |
| 21 | [电动螺丝刀拧螺丝 · Fasten Screw](#fasten_screw) | `fasten_screw` | `D3-T3-C1-H2` | `Pick Up` → `Fasten` → `Dock` |
| 22 | [折叠眼镜 · Fold Glasses](#fold_glasses) | `fold_glasses` | `D1-T2-C3-H2` | `Fold Temples` → `Lift & Place` |
| 23 | [文件夹收笔 · Folder Store Pen](#folder_store_pen) | `folder_store_pen` | `D1-T2-C2-H3` | `Lift Pen` → `Open` → `Store Pen` → `Close` |
| 24 | [桌面冰箱取饮料 · Fridge Drinks](#fridge_drinks) | `fridge_drinks` | `D2-T2-C2-H2` | `Open Door` → `Take Orange` → `Take Lime` → `Close Door` |
| 25 | [双手装水果 · Fruit Basket](#fruit_basket) | `fruit_basket` | `D1-T1-C2-H1` | `Fill Basket` |
| 26 | [锤子敲钉子 · Hammer](#hammer) | `hammer` | `D2-T2-C1-H1` | `Pick Up Hammer` → `Drive Nail` |
| 27 | [方销插入 · Insert Peg](#insert_peg) | `insert_peg` | `D1-T2-C1-H1` | `Insert Peg` |
| 28 | [插笔入筒 · Insert Pen](#insert_pen) | `insert_pen` | `D1-T1-C1-H1` | `Insert Pen` |
| 29 | [移液管插入容器 · Insert Pipette](#insert_pipette) | `insert_pipette` | `D2-T2-C1-H1` | `Insert Pipette` |
| 30 | [安装内存条并开机 · Install DIMM Power On](#install_dimm_power_on) | `install_dimm_power_on` | `D1-T2-C3-H2` | `Install DIMM` → `Power On` |
| 31 | [锅中取菜装碗 · Kitchen](#kitchen) | `kitchen` | `D1-T1-C1-H1` | `Move Potato` → `Move Meat 1` → `Move Meat 2` |
| 32 | [提水桶 · Lift Bucket](#lift_bucket) | `lift_bucket` | `D1-T2-C1-H2` | `Carry Bucket` |
| 33 | [双手搬纸箱 · Lift Carton](#lift_carton) | `lift_carton` | `D1-T3-C3-H1` | `Refresh Target`、`Move Carton` |
| 34 | [提水壶盖 · Lift Kettle Lid](#lift_kettle_lid) | `lift_kettle_lid` | `D1-T2-C1-H1` | `Lift Lid` → `Lower Lid` |
| 35 | [提锅盖 · Lift Pot Lid](#lift_pot_lid) | `lift_pot_lid` | `D2-T2-C1-H2` | `Lift Lid` → `Lower Lid` |
| 36 | [制作汉堡 · Make Burger](#make_burger) | `make_burger` | `D1-T1-C2-H2` | `Run All` / `Finish All` 或 `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top` |
| 37 | [盖笔帽并收纳 · Marker Capping](#marker_capping) | `marker_capping` | `D1-T2-C3-H2` | `Cap & Store` |
| 38 | [书架取书并摊开 · Open Book](#open_book) | `open_book` | `D1-T2-C3-H2` | `Take Book` → `Set Down` → `Open` |
| 39 | [落地冰箱开门 · Open Fridge](#open_fridge) | `open_fridge` | `D2-T2-C1-H1` | `Open Fridge` |
| 40 | [开合订书机 · Open Stapler](#open_stapler) | `open_stapler` | `D1-T2-C1-H1` | `Open` → `Close` |
| 41 | [单手转笔 · Pen Spin](#pen_spin) | `pen_spin` | `D4-T3-C1-H1` | `Grasp & Start`、`Forward`、`Reverse`、`Stop` |
| 42 | [插充电插头 · Plug Charger](#plug_charger) | `plug_charger` | `D1-T2-C1-H1` | `Plug In` |
| 43 | [电钻对准作业 · Power Drill](#power_drill) | `power_drill` | `D2-T2-C1-H2` | `Pick Up Drill` → `Align` → `Put Back` |
| 44 | [精准称重 · Precision Weighing](#precision_weighing) | `precision_weighing` | `D1-T2-C2-H2` | `Target (g)`（`1`–`100` 整数，默认 `50`）→ `Execute` |
| 45 | [擦黑板 · Erase Board](#proposal_05_erase_board) | `proposal_05_erase_board` | `D2-T3-C3-H2` | `Erase board` |
| 46 | [叉铲翻面包 · Turn Bread](#proposal_07_turn_bread) | `proposal_07_turn_bread` | `D2-T3-C4-H2` | `Turn bread` |
| 47 | [抽出书下毛笔 · Extract Brushpen](#proposal_16_extract_brushpen) | `proposal_16_extract_brushpen` | `D2-T3-C3-H2` | `Extract brushpen` |
| 48 | [异形拼块入框 · Pack Tetris](#proposal_24_pack_tetris) | `proposal_24_pack_tetris` | `D2-T2-C2-H2` | `Pack pieces` |
| 49 | [试管架换位 · Reindex Tubes](#proposal_27_reindex_tubes) | `proposal_27_reindex_tubes` | `D1-T2-C1-H3` | `Swap tubes` |
| 50 | [L 块过窄缝 · Extract L Piece](#proposal_28_extract_l_piece) | `proposal_28_extract_l_piece` | `D2-T1-C1-H1` | `Turn through gap` |
| 51 | [抽底书稳闹钟 · Extract Bottom Book](#proposal_31_bottom_book) | `proposal_31_bottom_book` | `D2-T3-C3-H3` | `Unload and pull` |
| 52 | [单手一次抓双瓶 · Two Bottles One Grasp](#proposal_38_two_bottles_one_grasp) | `proposal_38_two_bottles_one_grasp` | `D3-T2-C1-H1` | `Move both bottles` |
| 53 | [棒球帽空中换握 · Hat Brim Handover](#proposal_40_hat_brim) | `proposal_40_hat_brim` | `D2-T3-C3-H2` | `Regrip and turn` |
| 54 | [桌面滚球接球 · Roll and Catch](#proposal_43_roll_and_catch) | `proposal_43_roll_and_catch` | `D2-T2-C3-H2` | `Roll and catch` |
| 55 | [笔记本定点盖印 · Stamp Notebook](#proposal_50_stamp_notebook) | `proposal_50_stamp_notebook` | `D2-T2-C1-H2` | `Stamp notebook` |
| 56 | [铲勺协作托苹果 · Two Tools Apple](#proposal_52_two_tools_apple) | `proposal_52_two_tools_apple` | `D2-T3-C4-H2` | `Transfer apple` |
| 57 | [擀面杖滚压海绵 · Roller Sponge](#proposal_55_roller_sponge) | `proposal_55_roller_sponge` | `D2-T3-C3-H2` | `Roll over sponge` |
| 58 | [持盘擦拭正反面 · Wipe Plate Faces](#proposal_58_wipe_plate_faces) | `proposal_58_wipe_plate_faces` | `D2-T3-C3-H3` | `Wipe both faces` |
| 59 | [水平端盘运球 · Ball Plate Level](#proposal_63_ball_plate_level) | `proposal_63_ball_plate_level` | `D2-T3-C4-H1` | `Carry the plate` |
| 60 | [搭书本斜坡滚球 · Book Ramp Ball](#proposal_65_book_ramp_ball) | `proposal_65_book_ramp_ball` | `D2-T2-C2-H2` | `Build ramp and roll` |
| 61 | [单手量杯逐颗倒骰子 · Meter Dice Cup](#proposal_71_meter_dice_cup) | `proposal_71_meter_dice_cup` | `D2-T3-C2-H2` | `Pour one at a time` |
| 62 | [双手双杯倒球 · Cup to Cup Ball](#proposal_72_cup_to_cup_ball) | `proposal_72_cup_to_cup_ball` | `D2-T2-C3-H2` | `Pour golf ball` |
| 63 | [横放罐头金字塔 · Can Pyramid](#proposal_75_can_pyramid) | `proposal_75_can_pyramid` | `D1-T2-C2-H2` | `Stack cans` |
| 64 | [餐刀手柄安全交接 · Utensil Safe Handover](#proposal_76_utensil_safe_handover) | `proposal_76_utensil_safe_handover` | `D2-T3-C3-H2` | `Hand over knife safely` |
| 65 | [双手稳托装柠檬平底锅 · Loaded Skillet Support](#proposal_91_loaded_skillet_support) | `proposal_91_loaded_skillet_support` | `D2-T3-C3-H1` | `Move loaded skillet` |
| 66 | [抽积木叠高 · Pull Jenga Block](#pull_jenga_block) | `pull_jenga_block` | `D1-T3-C3-H3` | `Probe` → `Extract` → `Stack` |
| 67 | [旋转弹簧旋钮 · Rotate Knob](#rotate_knob) | `rotate_knob` | `D2-T3-C1-H1` | `Turn Knob` |
| 68 | [推拉美工刀 · Slide Utility Knife](#slide_utility_knife) | `slide_utility_knife` | `D3-T2-C3-H1` | `Extend and Retract` |
| 69 | [拆解鲁班锁 · Solve Burr Puzzle](#solve_burr_puzzle) | `solve_burr_puzzle` | `D2-T3-C3-H3` | `Brace` → `Pull Key` → `Park Key` → `Lift Post` |
| 70 | [实验室移液器按压 · SOP Lab Pipetting](#sop_lab_pipetting) | `sop_lab_pipetting` | `D3-T2-C1-H2` | `Pick Up` → `Press` → `Dock` |
| 71 | [积木叠放 · Stack Blocks](#stack_blocks) | `stack_blocks` | `D1-T2-C1-H2` | `Stack Cube` → `Add Cylinder` |
| 72 | [单反相机换镜头 · Swap DSLR Lens](#swap_dslr_lens) | `swap_dslr_lens` | `D2-T3-C3-H3` | `Remove 50mm` → `Mount 85mm` |
| 73 | [键盘打字 · Type Text](#type_text) | `type_text` | `D1-T2-C2-H2` | `文本框` → `Type` |
| 74 | [木制迷宫运钢珠 · Wooden Labyrinth](#wooden_labyrinth) | `wooden_labyrinth` | `D2-T3-C4-H2` | `Lift Board` → `Guide Marble` → `Set Down` |

## 全部任务详情

---

<a id="assembly_bench"></a>

### 三工位装配 · Assembly Bench (`assembly_bench`)

[![三工位装配](images/tasks/assembly_bench.jpg)](images/tasks/assembly_bench.jpg)

- **启动命令**：`revobench visualize --task assembly_bench`
- **DTCH**：`D3-T3-C2-H2`
- [下载本任务完整录像 · 0:50.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/assembly_bench.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Thread Nut`、`Mesh Gear`、`Insert Plug`（可任意顺序）
- **任务内容**：同一张装配台上的三个可组合工位：**Thread Nut** 用左手拇指和食指分两段搓转螺母（每段内手臂指令固定），**Mesh Gear** 和 **Insert Plug** 用右手拇指对握依次装入 40 齿中间齿轮和带键槽插头。
- **关键说明**：在 Isaac Sim 5.1.0 PhysX（480 Hz 子步、60 Hz 闭环控制）中运行；每步完成后已装工件保留在场景中，其余未完成按钮重新启用，双手 RevoSim MT 触觉自动切换至当前工件（`nut` / `gear40` / `plug`）。在固定布局下已通过 3 个单项、6 种双项和 6 种三项组合校验（连续三项约 49.3 秒，螺母旋入约 5.36 圈、下降 21.5 毫米）。按 **Reset** 恢复全部工位。

---

<a id="bakery_tongs"></a>

### 夹面包 · Bakery Tongs (`bakery_tongs`)

[![夹面包](images/tasks/bakery_tongs.jpg)](images/tasks/bakery_tongs.jpg)

- **启动命令**：`revobench visualize --task bakery_tongs`
- **DTCH**：`D3-T2-C1-H2`
- [下载本任务完整录像 · 0:38.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/bakery_tongs.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs`
- **任务内容**：右手从支架拿起面包夹，用拇指和其余手指直接捏合两条夹臂，依次把原味面包和芝麻面包夹到取餐托盘上，再将夹子放回支架。
- **关键说明**：固定布局下的 PhysX 接触驱动技能：两条 38 克面包均为独立自由刚体，手指放松时尾部铰链弹簧自动撑开夹口。每次搬运均校验双侧夹口同时夹住悬空面包，以及松夹后托盘稳稳承托。

---

<a id="beanbag_toss"></a>

### 双手沙包抛接 · Beanbag Toss (`beanbag_toss`)

[![双手沙包抛接](images/tasks/beanbag_toss.jpg)](images/tasks/beanbag_toss.jpg)

- **启动命令**：`revobench visualize --task beanbag_toss`
- **DTCH**：`D2-T3-C4-H2`
- [下载本任务完整录像 · 0:17.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/beanbag_toss.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Continuous Toss`、`Left → Right`、`Right → Left`、`Pick Up L`、`Pick Up R`
- **任务内容**：在机器人左右掌间单次抛接沙包、从桌面左右固定点拾起并翻腕托稳，或点击 **Continuous Toss** 从当前持包手（初次从右手）连续换手抛接 6 次。左右均以机器人自身为准。
- **关键说明**：五个按钮共用同一个 60 Hz 视触觉 DAgger 学生策略，输入仅为头部 256×192 RGB 图像、双手各 6 路法向载荷（五指与掌心，单位 N）及自身历史指令，不接收物体真值、实测关节角、按钮或示范视频。接触由 MuJoCo 以 480 Hz 求解、Isaac Sim 实时显示；连续点击时保留沙包状态与策略记忆，掉包后点 **Reset** 重置。

---

<a id="bun_weighing"></a>

### 夹馒头称重 · Bun Weighing (`bun_weighing`)

[![夹馒头称重](images/tasks/bun_weighing.jpg)](images/tasks/bun_weighing.jpg)

- **启动命令**：`revobench visualize --task bun_weighing`
- **DTCH**：`D3-T2-C1-H2`
- [下载本任务完整录像 · 1:09.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/bun_weighing.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Target (g)`（`12` / `24` / `36` / `50`）→ `Execute`、`Add One`、`Remove One`
- **任务内容**：右手拿起带拇指推杆的回弹夹，在餐盘和电子秤之间搬运馒头（前 3 个各 12 克、第 4 个 14 克）：可用 **Execute** 按目标克数（12 / 24 / 36 / 50 g，默认 36 g）从空秤自动称重，也可用 **Add One** / **Remove One** 沿用当前秤重逐个增减。
- **关键说明**：四指握柄、拇指按压推杆闭合夹口，松手由弹簧复张；手、夹子与馒头间纯靠 PhysX 物理接触传力。每次搬运校验双口悬空夹持，松夹后等待 0.5 秒稳定读数（均值误差不超过 0.25 克）；单步之间悬停待命，完成后自动归还夹子。

---

<a id="carry_dutch_oven"></a>

### 双手端铸铁锅 · Carry Dutch Oven (`carry_dutch_oven`)

[![双手端铸铁锅](images/tasks/carry_dutch_oven.jpg)](images/tasks/carry_dutch_oven.jpg)

- **启动命令**：`revobench visualize --task carry_dutch_oven`
- **DTCH**：`D2-T2-C3-H1`
- [下载 Blender 视频 · 1.5× · 16.56 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/02_carry_dutch_oven__bakery.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Carry Pot`
- **任务内容**：双手同步握住铸铁锅两侧提耳，将锅抬离桌面并移至右前方放稳后松手。
- **关键说明**：基于 PhysX 真实接触的双手搬运技能，无隐藏绑定，校验双手协同抬起与平稳落桌。

---

<a id="coffee_handle_turn"></a>

### 拧咖啡机手柄 · Coffee Handle Turn (`coffee_handle_turn`)

[![拧咖啡机手柄](images/tasks/coffee_handle_turn.jpg)](images/tasks/coffee_handle_turn.jpg)

- **启动命令**：`revobench visualize --task coffee_handle_turn`
- **DTCH**：`D1-T2-C1-H1`
- [下载 Blender 视频 · 1.5× · 11.67 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/14_coffee_handle_turn__coast_terrace.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Turn Handle` → `Return Handle`
- **任务内容**：右手夹住意式咖啡机手柄，沿圆弧转动约 30° 到位，再按需转回原位并松手。
- **关键说明**：两步接触驱动的 PhysX 铰链操作技能，完成 **Turn Handle** 后解锁 **Return Handle**。

---

<a id="coin_roll"></a>

### 指背翻币与双手抛接 · Coin Roll (`coin_roll`)

[![指背翻币与双手抛接](images/tasks/coin_roll.jpg)](images/tasks/coin_roll.jpg)

- **启动命令**：`revobench visualize --task coin_roll`
- **DTCH**：`D4-T3-C4-H2`
- [下载本任务完整录像 · 0:11.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/coin_roll.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Left Hand` / `Right Hand` + `Roll Left`、`Roll Right`、`Toss to L`、`Toss to R`
- **任务内容**：让硬币沿四指指背连续翻面三次，并直接抛给对侧手接稳与回抛。可直接点 **Toss to L** / **Toss to R**（字母指接币手）完成往返，也可先选 **Left Hand** / **Right Hand** 再点 **Roll Left** / **Roll Right** 自由组合，翻币途中可预约抛接。
- **关键说明**：在 Isaac Sim 5.1.0 PhysX（480 Hz 接触、60 Hz 固定起点离线开环规划，非 RL）中运行，查看器实时校验指背承托顺序、翻面、腾空与接稳，衔接动作沿用同一枚自由刚体硬币。食指抛出后支持回抛，小指抛出接稳即止；掉币后点 **Reset** 重试。

---

<a id="cube_reorient"></a>

### 单手魔方还原 · Cube · Single Hand (`cube_reorient`)

[![单手魔方还原](images/tasks/cube_reorient.jpg)](images/tasks/cube_reorient.jpg)

- **启动命令**：`revobench visualize --task cube_reorient`
- **DTCH**：`D4-T3-C1-H4`
- [下载本任务完整录像 · 0:07.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/cube_reorient.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve`
- **任务内容**：先按预设样例或随机 3/6 步打乱魔方，再由右手在掌中连续翻转魔方并逐层拧动还原，双臂伴随自然协同运动。
- **关键说明**：结合 Kociemba 求解器与内置 PyTorch 翻转策略（`teacher.pt`），可在右侧实时查看十指视触觉和双手压阻分布。

---

<a id="cup_hang"></a>

### 杯子挂架 · Cup Hang (`cup_hang`)

[![杯子挂架](images/tasks/cup_hang.jpg)](images/tasks/cup_hang.jpg)

- **启动命令**：`revobench visualize --task cup_hang`
- **DTCH**：`D2-T2-C1-H1`
- [下载 Blender 视频 · 1.5× · 22.28 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/16_cup_hang__pottery.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Hang Cup`
- **任务内容**：拿起桌面上的杯子，翻转杯口套到木质杯架支杆上，确认杯架承重后再松手撤回。
- **关键说明**：基于 PhysX 真实接触校验杯架承托状态，确保松手后杯子稳挂不掉落。

---

<a id="daily_tabletop_scrub_cup_interior"></a>

### 刷杯子内侧 · Scrub Cup Interior (`daily_tabletop_scrub_cup_interior`)

[![刷杯子内侧](images/tasks/daily_tabletop_scrub_cup_interior.jpg)](images/tasks/daily_tabletop_scrub_cup_interior.jpg)

- **启动命令**：`revobench visualize --task daily_tabletop_scrub_cup_interior`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:24.6](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/daily_tabletop_scrub_cup_interior.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Scrub cup interior`
- **任务内容**：左手扶稳桌面上的马克杯，右手拿起圆头杯刷，伸入杯内沿内壁刷洗，再将杯刷放回桌面。
- **关键说明**：杯刷须接触杯子内壁的至少 3 个象限。相对杯体，刷头和接触点的净绕行角均须 ≥270°，受力覆盖角均须 ≥270°。使用 Isaac Sim 5.1.0 PhysX（480 Hz），双手 RevoSim MT 目标为 `Mug + brush`。

---

<a id="daily_tabletop_sweep_waste_into_dustpan"></a>

### 桌面扫垃圾入簸箕 · Sweep Waste Into Dustpan (`daily_tabletop_sweep_waste_into_dustpan`)

[![桌面扫垃圾入簸箕](images/tasks/daily_tabletop_sweep_waste_into_dustpan.jpg)](images/tasks/daily_tabletop_sweep_waste_into_dustpan.jpg)

- **启动命令**：`revobench visualize --task daily_tabletop_sweep_waste_into_dustpan`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:11.8](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/daily_tabletop_sweep_waste_into_dustpan.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Sweep into Pan`
- **任务内容**：双手正手俯握桌面毛刷与簸箕手柄，将簸箕薄唇贴紧桌面，一趟把三团纸直接扫过薄唇入斗，随后撤出毛刷并保持纸团稳停斗内。
- **关键说明**：在原生 PhysX（480 Hz）中校验正手握持姿态、刷毛全程贴桌压触、纯刷毛直接推纸越唇（零手触纸、零回滚）、刷子退出后 3 团纸持续由斗底支撑超 5 秒，以及双手十指 RevoSim MT 触觉（`Dustpan + brush`）。

---

<a id="daily_tabletop_unscrew_bottle_cap"></a>

### 双手拧开塑料瓶盖 · Unscrew Bottle Cap (`daily_tabletop_unscrew_bottle_cap`)

[![双手拧开塑料瓶盖](images/tasks/daily_tabletop_unscrew_bottle_cap.jpg)](images/tasks/daily_tabletop_unscrew_bottle_cap.jpg)

- **启动命令**：`revobench visualize --task daily_tabletop_unscrew_bottle_cap`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:18.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/daily_tabletop_unscrew_bottle_cap.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Unscrew bottle cap`
- **任务内容**：左手直接环抱稳住直立在桌面的圆柱瓶身，右手捏持蓝色大口罗纹瓶盖沿逆时针方向通过真实三组螺旋斜槽旋松脱扣，提起完全离开瓶口后单独轻放到桌面并撤臂稳停。
- **关键说明**：在原生 PhysX（480 Hz）中以零关节、零假耳块的自由刚体物理螺纹实现真实拧盖；校验螺旋升程与斜面承重（并附直拔对照验证不旋转即被物理螺纹锁死）、瓶底全程贴桌（漂移 ≤20 mm）、瓶盖终态净距 ≥10 mm、静置 2 秒及双手 RevoSim MT 触觉（`Bottle + cap`）。

---

<a id="desk_books"></a>

### 合书并整理书架 · Desk Books (`desk_books`)

[![合书并整理书架](images/tasks/desk_books.jpg)](images/tasks/desk_books.jpg)

- **启动命令**：`revobench visualize --task desk_books`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 0:59.1](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_books.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine`
- **任务内容**：先合上横跨在另外两本书上的敞开精装书，再用双手依次将三本书平放叠进低书架。
- **关键说明**：六个可组合 **Desk** 整理场景之一；支持 **Run All** 连续完成、按步单独执行或中途点 **Finish All** 续跑，每步继承上一步物理状态，触觉目标依次切换至 `cover`、`book`、`atlas`、`alpine`。

---

<a id="desk_cup"></a>

### 收纳茶具并挂杯 · Desk Cup (`desk_cup`)

[![收纳茶具并挂杯](images/tasks/desk_cup.jpg)](images/tasks/desk_cup.jpg)

- **启动命令**：`revobench visualize --task desk_cup`
- **DTCH**：`D2-T2-C1-H2`
- [下载本任务完整录像 · 1:25.7](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_cup.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Store Scoop` → `Remove Lid` → `Hang Cup`
- **任务内容**：依次将茶勺和杯盖放入托盘的两个收纳格，再拿起杯子翻转并挂上桌面杯架。
- **关键说明**：可组合 **Desk** 场景，支持分步及 **Run All** / **Finish All** 连续执行，步间延续真实物理状态，触觉目标按步切换至茶勺、杯盖和杯子。

---

<a id="desk_drawer"></a>

### 开抽屉收纳文具 · Desk Drawer (`desk_drawer`)

[![开抽屉收纳文具](images/tasks/desk_drawer.jpg)](images/tasks/desk_drawer.jpg)

- **启动命令**：`revobench visualize --task desk_drawer`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 0:45.2](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_drawer.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer`
- **任务内容**：清走挡在抽屉前的纸团，拉开抽屉，左手放入橡皮、右手放入小型订书机，最后推回抽屉关紧。
- **关键说明**：五步可组合 **Desk** 场景，抽屉为真实滑动副，支持 **Run All** / **Finish All** 衔接执行，并自动切换触觉跟踪目标。

---

<a id="desk_glasses"></a>

### 折眼镜并入盒 · Desk Glasses (`desk_glasses`)

[![折眼镜并入盒](images/tasks/desk_glasses.jpg)](images/tasks/desk_glasses.jpg)

- **启动命令**：`revobench visualize --task desk_glasses`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 0:30.3](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_glasses.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Fold Temples` → `Store Glasses`
- **任务内容**：折起眼镜两侧镜腿，双手夹住镜框两端，将折叠好的眼镜平稳放入敞开的浅眼镜盒中。
- **关键说明**：可组合 **Desk** 场景，镜腿带真实铰链，校验眼镜稳妥落盒，支持 **Run All** / **Finish All**。

---

<a id="desk_organization"></a>

### 桌面整理并关灯 · Desk Organization (`desk_organization`)

[![桌面整理并关灯](images/tasks/desk_organization.jpg)](images/tasks/desk_organization.jpg)

- **启动命令**：`revobench visualize --task desk_organization`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 1:04.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/desk_organization.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off`
- **任务内容**：分两次将桌面纸团丢入垃圾桶，手机归入充电座，耳机挂上支架，最后用左手食指按下弹簧开关关灯。
- **关键说明**：五步可组合 **Desk** 场景，包含真实的弹簧开关触发与灯光响应，支持 **Run All** / **Finish All** 及按步切换触觉目标。

---

<a id="desk_pens"></a>

### 盖笔帽并分类插笔 · Desk Pens (`desk_pens`)

[![盖笔帽并分类插笔](images/tasks/desk_pens.jpg)](images/tasks/desk_pens.jpg)

- **启动命令**：`revobench visualize --task desk_pens`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 1:22.5](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_pens.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen`
- **任务内容**：先用双手给散落的记号笔盖上笔帽并放入笔筒，再将蓝、琥珀、绿三支散落的笔依次插进对应颜色的收纳格。
- **关键说明**：四步可组合 **Desk** 场景，融合双手盖帽与分色插笔，支持 **Run All** / **Finish All** 并按步跟踪每支笔的触觉。

---

<a id="dj_turntable"></a>

### DJ 打碟 · DJ Turntable (`dj_turntable`)

[![DJ 打碟](images/tasks/dj_turntable.jpg)](images/tasks/dj_turntable.jpg)

- **启动命令**：`revobench visualize --task dj_turntable`
- **DTCH**：`D1-T2-C2-H2`
- [下载 Blender 视频 · 1.5× · 14.41 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/07_dj_turntable__jazz.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`DJ Set`
- **任务内容**：左手放在唱盘上来回搓碟，同时右手依次敲击四个节奏鼓垫。
- **关键说明**：双手异步协同的 PhysX 接触驱动技能，同时演示左手连续摩擦与右手离散按键。

---

<a id="double_dice_reorient"></a>

### 双手骰子翻面 · Double Dice Reorient (`double_dice_reorient`)

[![双手骰子翻面](images/tasks/double_dice_reorient.jpg)](images/tasks/double_dice_reorient.jpg)

- **启动命令**：`revobench visualize --task double_dice_reorient`
- **DTCH**：`D4-T3-C2-H1`
- [下载本任务完整录像 · 0:02.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/double_dice_reorient.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Left`（`1`–`6`）、`Right`（`1`–`6`）→ `Turn`
- **任务内容**：每次 `Turn` 都独立从两颗骰子 1 点朝上的托握姿态开始。双手掌心朝上，手指在掌内主动滚动骰子，并根据朝向反馈持续纠偏。
- **关键说明**：左右目标点数共有 36 种组合。结束时，两颗骰子的目标面都须对准正上方，且每只手至少有两根手指保持与骰子接触。

---

<a id="fasten_screw"></a>

### 电动螺丝刀拧螺丝 · Fasten Screw (`fasten_screw`)

[![电动螺丝刀拧螺丝](images/tasks/fasten_screw.jpg)](images/tasks/fasten_screw.jpg)

- **启动命令**：`revobench visualize --task fasten_screw`
- **DTCH**：`D3-T3-C1-H2`
- [下载 Blender 视频 · 1.5× · 16.47 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/23_fasten_screw__wind_saltflats.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Pick Up` → `Fasten` → `Dock`
- **任务内容**：从支架取出电动螺丝刀，对准螺钉并按下开关拧紧，再将螺丝刀放回支架。
- **关键说明**：三步接触驱动的 PhysX 工具使用技能，按顺序逐级解锁并校验工具归位。

---

<a id="fold_glasses"></a>

### 折叠眼镜 · Fold Glasses (`fold_glasses`)

[![折叠眼镜](images/tasks/fold_glasses.jpg)](images/tasks/fold_glasses.jpg)

- **启动命令**：`revobench visualize --task fold_glasses`
- **DTCH**：`D1-T2-C3-H2`
- [下载 Blender 视频 · 1.5× · 33.74 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/10_fold_glasses__cinema.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Fold Temples` → `Lift & Place`
- **任务内容**：两只食指先将左右镜腿向内合拢，再双手夹起镜框抬离桌面并放回。
- **关键说明**：两步 PhysX 技能，左右手分别跟踪各自接触的镜腿，第二步自动切换触觉目标至镜框。

---

<a id="folder_store_pen"></a>

### 文件夹收笔 · Folder Store Pen (`folder_store_pen`)

[![文件夹收笔](images/tasks/folder_store_pen.jpg)](images/tasks/folder_store_pen.jpg)

- **启动命令**：`revobench visualize --task folder_store_pen`
- **DTCH**：`D1-T2-C2-H3`
- [下载本任务完整录像 · 0:40.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/folder_store_pen.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Lift Pen` → `Open` → `Store Pen` → `Close`
- **任务内容**：右手夹起桌面上的笔，左手翻开文件夹封面，将笔放入夹内后再合上封面。
- **关键说明**：四步双手协同 PhysX 技能，按步骤在笔杆与文件夹封面间切换触觉目标。

---

<a id="fridge_drinks"></a>

### 桌面冰箱取饮料 · Fridge Drinks (`fridge_drinks`)

[![桌面冰箱取饮料](images/tasks/fridge_drinks.jpg)](images/tasks/fridge_drinks.jpg)

- **启动命令**：`revobench visualize --task fridge_drinks`
- **DTCH**：`D2-T2-C2-H2`
- [下载本任务完整录像 · 0:30.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/fridge_drinks.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Open Door` → `Take Orange` → `Take Lime` → `Close Door`
- **任务内容**：右手抓住竖把手将桌面小冰箱门拉开约 80°，左手依次取出橙汁和青柠饮料直立放在桌上，最后右手推把手关紧冰箱门。
- **关键说明**：采用五次 B 样条平滑手臂过渡（放完橙汁后顺势伸向青柠瓶，减少无效收臂），全程 PhysX 真实接触驱动，校验悬空抓取、双瓶直立稳放及门轴被动闭合；触觉目标依次切换至门、橙汁、青柠瓶和门。

---

<a id="fruit_basket"></a>

### 双手装水果 · Fruit Basket (`fruit_basket`)

[![双手装水果](images/tasks/fruit_basket.jpg)](images/tasks/fruit_basket.jpg)

- **启动命令**：`revobench visualize --task fruit_basket`
- **DTCH**：`D1-T1-C2-H1`
- [下载本任务完整录像 · 0:10.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/fruit_basket.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Fill Basket`
- **任务内容**：左右手交替协同抓起五种水果（苹果、柠檬、青柠、橘子、梨）并依次放入藤篮，一只手运送时另一只手提前伸向下一颗。
- **关键说明**：固定布局下的 PhysX 技能，五颗水果与藤篮均为自由刚体；校验拇指与对侧指尖夹持越过篮沿，松手后藤篮直立且五颗水果全部停稳于篮沿以下，触觉面板按顺序跟踪当前水果。

---

<a id="hammer"></a>

### 锤子敲钉子 · Hammer (`hammer`)

[![锤子敲钉子](images/tasks/hammer.jpg)](images/tasks/hammer.jpg)

- **启动命令**：`revobench visualize --task hammer`
- **DTCH**：`D2-T2-C1-H1`
- [下载 Blender 视频 · 1.5× · 13.53 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/22_hammer__tram_depot.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Pick Up Hammer` → `Drive Nail`
- **任务内容**：握住锤柄抬起锤子，将锤头对准木块上的钉子并将其敲入。
- **关键说明**：两步接触驱动的 PhysX 工具操作技能，完成握持抬起后解锁敲击动作。

---

<a id="insert_peg"></a>

### 方销插入 · Insert Peg (`insert_peg`)

[![方销插入](images/tasks/insert_peg.jpg)](images/tasks/insert_peg.jpg)

- **启动命令**：`revobench visualize --task insert_peg`
- **DTCH**：`D1-T2-C1-H1`
- [下载 Blender 视频 · 1.5× · 38.81 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/09_insert_peg__aurora_station.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Insert Peg`
- **任务内容**：夹起桌面上的方形销钉，转腕 90° 对准底座方孔后平稳插入。
- **关键说明**：接触驱动的 PhysX 精密插装技能，需要先完成姿态对准再沿轴向插入。

---

<a id="insert_pen"></a>

### 插笔入筒 · Insert Pen (`insert_pen`)

[![插笔入筒](images/tasks/insert_pen.jpg)](images/tasks/insert_pen.jpg)

- **启动命令**：`revobench visualize --task insert_pen`
- **DTCH**：`D1-T1-C1-H1`
- [下载 Blender 视频 · 1.5× · 19.51 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/19_insert_pen__textile_mill.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Insert Pen`
- **任务内容**：夹起平放的笔，转腕立起后放入笔筒并松手。
- **关键说明**：单步 PhysX 抓取、转姿与插入技能，松手后由笔筒真实物理承托。

---

<a id="insert_pipette"></a>

### 移液管插入容器 · Insert Pipette (`insert_pipette`)

[![移液管插入容器](images/tasks/insert_pipette.jpg)](images/tasks/insert_pipette.jpg)

- **启动命令**：`revobench visualize --task insert_pipette`
- **DTCH**：`D2-T2-C1-H1`
- [下载本任务完整录像 · 0:17.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/insert_pipette.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Insert Pipette`
- **任务内容**：从支架夹起移液管，转至竖直姿态后将管尖伸入玻璃容器并保持稳握。
- **关键说明**：精密 PhysX 接触操作技能，校验移液管竖直对准并无碰撞进入容器口。

---

<a id="install_dimm_power_on"></a>

### 安装内存条并开机 · Install DIMM Power On (`install_dimm_power_on`)

[![安装内存条并开机](images/tasks/install_dimm_power_on.jpg)](images/tasks/install_dimm_power_on.jpg)

- **启动命令**：`revobench visualize --task install_dimm_power_on`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 0:21.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/install_dimm_power_on.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Install DIMM` → `Power On`
- **任务内容**：查看器默认启动场景：双手取出内存条对准主板插槽压入坐稳，确认后由右手食指按下机箱电源键，点亮灯带并启动风扇。
- **关键说明**：两步 PhysX 技能，确认内存条安装到位后解锁 **Power On**，触觉目标自动从 `dimm` 切换为 `power_cap`。

---

<a id="kitchen"></a>

### 锅中取菜装碗 · Kitchen (`kitchen`)

[![锅中取菜装碗](images/tasks/kitchen.jpg)](images/tasks/kitchen.jpg)

- **启动命令**：`revobench visualize --task kitchen`
- **DTCH**：`D1-T1-C1-H1`
- [下载本任务完整录像 · 0:48.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/kitchen.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Move Potato` → `Move Meat 1` → `Move Meat 2`
- **任务内容**：从平底锅中依次夹起一块土豆和两块肉，分别转运放入旁边的碗中。
- **关键说明**：三步 PhysX 接触搬运技能，触觉面板按步骤自动跟踪当前食材对象。

---

<a id="lift_bucket"></a>

### 提水桶 · Lift Bucket (`lift_bucket`)

[![提水桶](images/tasks/lift_bucket.jpg)](images/tasks/lift_bucket.jpg)

- **启动命令**：`revobench visualize --task lift_bucket`
- **DTCH**：`D1-T2-C1-H2`
- [下载本任务完整录像 · 0:24.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/lift_bucket.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Carry Bucket`
- **任务内容**：先提起水桶的活动提手，将水桶搬动至目标位置放稳后再松手。
- **关键说明**：带活动提手铰链的 PhysX 接触搬运技能，校验松手后水桶保持直立平稳。

---

<a id="lift_carton"></a>

### 双手搬纸箱 · Lift Carton (`lift_carton`)

[![双手搬纸箱](images/tasks/lift_carton.jpg)](images/tasks/lift_carton.jpg)

- **启动命令**：`revobench visualize --task lift_carton`
- **DTCH**：`D1-T3-C3-H1`
- [下载 Blender 视频 · 1.5× · 7.40 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/01_lift_carton__warehouse.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Refresh Target`、`Move Carton`
- **任务内容**：双手合抱抬起纸箱并搬运至目标标记位放稳；搬运前可随时点 **Refresh Target** 刷新目标位置与朝向。
- **关键说明**：支持在可达工作空间内随机刷新目标位姿，全程 PhysX 接触校验双手合抱与落位稳定性。

---

<a id="lift_kettle_lid"></a>

### 提水壶盖 · Lift Kettle Lid (`lift_kettle_lid`)

[![提水壶盖](images/tasks/lift_kettle_lid.jpg)](images/tasks/lift_kettle_lid.jpg)

- **启动命令**：`revobench visualize --task lift_kettle_lid`
- **DTCH**：`D1-T2-C1-H1`
- [下载 Blender 视频 · 1.5× · 14.27 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/08_lift_kettle_lid__bamboo_garden.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Lift Lid` → `Lower Lid`
- **任务内容**：右手拇指和食指捏住水壶盖提钮将盖子提起，再平稳放回壶口并松手。
- **关键说明**：两步 PhysX 捏持技能，实时校验双指接触力与归位坐稳状态。

---

<a id="lift_pot_lid"></a>

### 提锅盖 · Lift Pot Lid (`lift_pot_lid`)

[![提锅盖](images/tasks/lift_pot_lid.jpg)](images/tasks/lift_pot_lid.jpg)

- **启动命令**：`revobench visualize --task lift_pot_lid`
- **DTCH**：`D2-T2-C1-H2`
- [下载本任务完整录像 · 0:27.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/lift_pot_lid.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Lift Lid` → `Lower Lid`
- **任务内容**：`Lift Lid` 用右手三指提起锅盖，放到桌面后松手。`Lower Lid` 从桌面重新抓住提手，将锅盖水平放回锅沿。
- **关键说明**：锅盖可自由移动。每一步都须在手完全离开后，确认锅盖在指定承托面上水平停稳。锅身须全程保持原位。

---

<a id="make_burger"></a>

### 制作汉堡 · Make Burger (`make_burger`)

[![制作汉堡](images/tasks/make_burger.jpg)](images/tasks/make_burger.jpg)

- **启动命令**：`revobench visualize --task make_burger`
- **DTCH**：`D1-T1-C2-H2`
- [下载本任务完整录像 · 0:20.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/make_burger.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top`
- **任务内容**：从六个独立餐盘中依次抓取食材叠放至中央装盘位：底面包、肉饼、芝士、番茄、生菜、芝麻顶包。点 **Run All** 可双臂交错连续制作（一只手叠放时另一只手已提前伸向下一盘），也可逐层点击并随时点 **Finish All** 续完。
- **关键说明**：采用五次 B 样条平滑轨迹与双臂交错调度（六层全程约 19.0 秒，无双臂碰撞）。六层食材均为独立 PhysX 刚体，逐层校验承托稳定性并自动切换触觉跟踪目标。

---

<a id="marker_capping"></a>

### 盖笔帽并收纳 · Marker Capping (`marker_capping`)

[![盖笔帽并收纳](images/tasks/marker_capping.jpg)](images/tasks/marker_capping.jpg)

- **启动命令**：`revobench visualize --task marker_capping`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 0:27.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/marker_capping.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Cap & Store`
- **任务内容**：左手捏起桌上的记号笔、右手捏起红色笔盖，双手转腕对准笔尖与盖口并盖紧，右手松开后左手将笔尾朝下放入笔筒。
- **关键说明**：固定布局下的 PhysX 技能，笔杆、空心笔盖与笔筒均为独立刚体；校验盖口贴近止口、搬运中笔盖不脱落以及撤臂后笔筒稳稳托住，触觉面板跟踪笔杆。

---

<a id="open_book"></a>

### 书架取书并摊开 · Open Book (`open_book`)

[![书架取书并摊开](images/tasks/open_book.jpg)](images/tasks/open_book.jpg)

- **启动命令**：`revobench visualize --task open_book`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 0:22.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/open_book.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Take Book` → `Set Down` → `Open`
- **任务内容**：双手从斜放 8° 的书架上抽出精装书，放到机器人面前的桌面，随后左手扶住书脊、右手从封面边缘下方勾起并将书摊平至 180°。
- **关键说明**：三步 PhysX 接触技能，采用被动书脊铰链（暂不支持逐页翻动）；校验离架抽出与摊平后两半书体均由桌面平稳承托，触觉目标自动从书体切换至封面。

---

<a id="open_fridge"></a>

### 落地冰箱开门 · Open Fridge (`open_fridge`)

[![落地冰箱开门](images/tasks/open_fridge.jpg)](images/tasks/open_fridge.jpg)

- **启动命令**：`revobench visualize --task open_fridge`
- **DTCH**：`D2-T2-C1-H1`
- [下载本任务完整录像 · 0:07.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/open_fridge.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Open Fridge`
- **任务内容**：机器人正面面向落地双门冰箱，右手手指勾住竖把手后方，沿圆弧将上层冷藏门拉开约 60° 后松手，下层冷冻门保持关闭。
- **关键说明**：带被动阻尼铰链的 PhysX 接触技能；执行期间校验多指与把手接触，撤臂后门须停稳在至少 50° 开度，点 **Reset** 恢复关门状态。

---

<a id="open_stapler"></a>

### 开合订书机 · Open Stapler (`open_stapler`)

[![开合订书机](images/tasks/open_stapler.jpg)](images/tasks/open_stapler.jpg)

- **启动命令**：`revobench visualize --task open_stapler`
- **DTCH**：`D1-T2-C1-H1`
- [下载 Blender 视频 · 1.5× · 15.47 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/21_open_stapler__station.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Open` → `Close`
- **任务内容**：右手捏起并掀开订书机上盖铰链，再按需将其合拢并松手。
- **关键说明**：两步 PhysX 铰链机构接触技能，校验掀开时的稳定捏持与合盖到位。

---

<a id="pen_spin"></a>

### 单手转笔 · Pen Spin (`pen_spin`)

[![单手转笔](images/tasks/pen_spin.jpg)](images/tasks/pen_spin.jpg)

- **启动命令**：`revobench visualize --task pen_spin`
- **DTCH**：`D4-T3-C1-H1`
- [下载 Blender 视频 · 1.5× · 10.00 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/06_pen_spin__classroom.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Grasp & Start`、`Forward`、`Reverse`、`Stop`
- **任务内容**：右手抓起笔并开始连续掌中转笔，运行中可随时点击 **Forward**、**Reverse** 或 **Stop** 切换旋转方向或制动停稳。
- **关键说明**：由内置 ONNX 强化学习策略（`policy_v40.onnx`）实时驱动，支持在右侧同步查看指尖与掌面触觉反馈。

---

<a id="plug_charger"></a>

### 插充电插头 · Plug Charger (`plug_charger`)

[![插充电插头](images/tasks/plug_charger.jpg)](images/tasks/plug_charger.jpg)

- **启动命令**：`revobench visualize --task plug_charger`
- **DTCH**：`D1-T2-C1-H1`
- [下载本任务完整录像 · 0:23.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/plug_charger.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Plug In`
- **任务内容**：左手夹起充电器插头，对准插孔平稳插入到位后松手。
- **关键说明**：单步接触驱动的 PhysX 插装技能，校验对准精度与平稳插入。

---

<a id="power_drill"></a>

### 电钻对准作业 · Power Drill (`power_drill`)

[![电钻对准作业](images/tasks/power_drill.jpg)](images/tasks/power_drill.jpg)

- **启动命令**：`revobench visualize --task power_drill`
- **DTCH**：`D2-T2-C1-H2`
- [下载 Blender 视频 · 1.5× · 31.04 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/03_power_drill__letterpress.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Pick Up Drill` → `Align` → `Put Back`
- **任务内容**：从桌面握起手持电钻，将钻头朝下对准目标木板上方悬停，再将电钻稳放回桌面并松手。
- **关键说明**：三步 PhysX 工具操作技能，依次校验抓起、对准悬停与直立归位。

---

<a id="precision_weighing"></a>

### 精准称重 · Precision Weighing (`precision_weighing`)

[![精准称重](images/tasks/precision_weighing.jpg)](images/tasks/precision_weighing.jpg)

- **启动命令**：`revobench visualize --task precision_weighing`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 0:15.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/precision_weighing.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Target (g)`（`1`–`100` 整数，默认 `50`）→ `Execute`
- **任务内容**：秤自动去皮后，左手食指推动每次 8 颗金色珠（8 g）的粗加量勺，右手食指推动每次 1 颗青色珠（1 g）的微调量勺，按目标克数闭环加料至 1–100 g。
- **关键说明**：闭环 PhysX 称重控制：每次加料后等待读数稳定再决定下一勺，界面显示滤去瞬时落珠冲击；撤臂后要求原始读数稳定 0.5 秒、平均误差 ≤ 0.25 克且盘内珠数一致，卡料、洒落或超重均报错。

---

<a id="proposal_05_erase_board"></a>

### 擦黑板 · Erase Board (`proposal_05_erase_board`)

[![擦黑板](images/tasks/proposal_05_erase_board.jpg)](images/tasks/proposal_05_erase_board.jpg)

- **启动命令**：`revobench visualize --task proposal_05_erase_board`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:28.9](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_05_erase_board.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Erase board`
- **任务内容**：左手扶稳桌面小黑板顶部边框，右手拿起黑板擦，将黑色毛毡面平贴板面往复擦拭后再放回桌面。
- **关键说明**：毛毡面与板面的夹角须 ≤15°，目标区域内的有效擦拭覆盖率须 ≥90%。原生 PhysX（480 Hz）还会校验接触载荷和左手扶板的稳定性。双手 RevoSim MT 目标为 `Chalkboard + eraser`。

---

<a id="proposal_07_turn_bread"></a>

### 叉铲翻面包 · Turn Bread (`proposal_07_turn_bread`)

[![叉铲翻面包](images/tasks/proposal_07_turn_bread.jpg)](images/tasks/proposal_07_turn_bread.jpg)

- **启动命令**：`revobench visualize --task proposal_07_turn_bread`
- **DTCH**：`D2-T3-C4-H2`
- [下载本任务完整录像 · 0:34.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_07_turn_bread.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Turn bread`
- **任务内容**：双手正手握起四齿餐叉与平铲并抬离桌面，右铲平托入吐司底面、左叉顶边配合将吐司完整翻转 180°，由左叉承接缓降、归中稳停后放回工具。
- **关键说明**：在原生 PhysX（480 Hz）中运行的自由刚体双工具协同技能（手柄与金属工作面区分真实摩擦）；校验盘内 180° 完整翻面、全程向上支撑连续、正手俯握姿态、零手触吐司以及双手十指 RevoSim MT 触觉（`Fork + spatula`）。

---

<a id="proposal_16_extract_brushpen"></a>

### 抽出书下毛笔 · Extract Brushpen (`proposal_16_extract_brushpen`)

[![抽出书下毛笔](images/tasks/proposal_16_extract_brushpen.jpg)](images/tasks/proposal_16_extract_brushpen.jpg)

- **启动命令**：`revobench visualize --task proposal_16_extract_brushpen`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:11.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_16_extract_brushpen.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Extract brushpen`
- **任务内容**：左手轻压稳住压在竹节毛笔杆上的精装书，右手正手握住外露笔杆沿轴平稳抽出，抬离后轻放于书旁桌面并撤回双手。
- **关键说明**：在原生 PhysX（480 Hz）中校验真实书压初态、笔锋零触碰、书本水平位移 ≤20 mm 与抬高 ≤30 mm、终态书笔分离 ≥20 mm、正手姿态以及双手同步 RevoSim MT 触觉（`Book + brushpen`）。

---

<a id="proposal_24_pack_tetris"></a>

### 异形拼块入框 · Pack Tetris (`proposal_24_pack_tetris`)

[![异形拼块入框](images/tasks/proposal_24_pack_tetris.jpg)](images/tasks/proposal_24_pack_tetris.jpg)

- **启动命令**：`revobench visualize --task proposal_24_pack_tetris`
- **DTCH**：`D2-T2-C2-H2`
- [下载本任务完整录像 · 0:34.7](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_24_pack_tetris.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Pack pieces`
- **任务内容**：左右手分工正手俯握 Z、T、L、I 四块带倒角实木拼块，依次抬离桌面、空中旋正并装入胡桃木拼图框的对应轮廓格位，撤臂后稳停。
- **关键说明**：在原生 PhysX（480 Hz）中运行的无把手侧壁抓放技能；校验每块真实抬离与空中转向、终态误差 ≤3 mm / ≤5°、块间零碰撞且稳停 2 秒，以及操作手五指 RevoSim MT 触觉（`T + I  /  Z + L`）。

---

<a id="proposal_27_reindex_tubes"></a>

### 试管架换位 · Reindex Tubes (`proposal_27_reindex_tubes`)

[![试管架换位](images/tasks/proposal_27_reindex_tubes.jpg)](images/tasks/proposal_27_reindex_tubes.jpg)

- **启动命令**：`revobench visualize --task proposal_27_reindex_tubes`
- **DTCH**：`D1-T2-C1-H3`
- [下载本任务完整录像 · 0:27.3](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_27_reindex_tubes.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Swap tubes`
- **任务内容**：借助胡桃木试管架上的第 4 个空孔，右手分三步完成 1 号红管与 3 号蓝管的纯竖直拔出、高位横移与插回交换，2 号黄管保持不动。
- **关键说明**：在原生 PhysX（480 Hz）中运行的受限孔位插拔技能（上部握区与下部滑插段差异化摩擦）；校验拔出前无提前横移、高位越管净空、架子与见证管极微漂移、倾角 ≤10° 及三指 RevoSim MT 触觉（`Sample tubes`）。

---

<a id="proposal_28_extract_l_piece"></a>

### L 块过窄缝 · Extract L Piece (`proposal_28_extract_l_piece`)

[![L 块过窄缝](images/tasks/proposal_28_extract_l_piece.jpg)](images/tasks/proposal_28_extract_l_piece.jpg)

- **启动命令**：`revobench visualize --task proposal_28_extract_l_piece`
- **DTCH**：`D2-T1-C1-H1`
- [下载本任务完整录像 · 0:16.8](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_28_extract_l_piece.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Turn through gap`
- **任务内容**：右手正手俯握实木 L 形拼块，在低位将长臂送入精装书与茶叶盒构成的窄通道，在喉部平滑转动让短臂尾脚依次通过，出缝后回正放入目标区。
- **关键说明**：在原生 PhysX（480 Hz）中以真实扫描书与茶叶盒构建窄缝；校验真实净宽阻止直推、低位防越顶（≤30 mm 且低于书顶）、缝内转向 >30°、零碰障碍且障碍位移 ≤10 mm，以及五指 RevoSim MT 触觉（`L piece`）。

---

<a id="proposal_31_bottom_book"></a>

### 抽底书稳闹钟 · Extract Bottom Book (`proposal_31_bottom_book`)

[![抽底书稳闹钟](images/tasks/proposal_31_bottom_book.jpg)](images/tasks/proposal_31_bottom_book.jpg)

- **启动命令**：`revobench visualize --task proposal_31_bottom_book`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:15.1](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_31_bottom_book.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Unload and pull`
- **任务内容**：左手稳夹载有自由木框闹钟的硬皮笔记本长边并小幅抬离卸荷，右手压住底书外露封面平稳沿桌面抽出，随后左手将笔记本连同闹钟轻放回桌面并撤回双手。
- **关键说明**：在原生 PhysX（480 Hz）中构建真实三层自由刚体堆叠；校验全程机器人零触碰闹钟、闹钟相对位移 ≤20 mm 与倾角 ≤15°、底书完全抽离且末 2 秒无手稳停，以及双手四指同步 RevoSim MT 触觉（`Notebook + book`）。

---

<a id="proposal_38_two_bottles_one_grasp"></a>

### 单手一次抓双瓶 · Two Bottles One Grasp (`proposal_38_two_bottles_one_grasp`)

[![单手一次抓双瓶](images/tasks/proposal_38_two_bottles_one_grasp.jpg)](images/tasks/proposal_38_two_bottles_one_grasp.jpg)

- **启动命令**：`revobench visualize --task proposal_38_two_bottles_one_grasp`
- **DTCH**：`D3-T2-C1-H1`
- [下载本任务完整录像 · 0:15.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_38_two_bottles_one_grasp.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Move both bottles`
- **任务内容**：仅用右手从上方一次包夹香水瓶与保湿油瓶，保持双瓶直立共同抬高并跨桌平移至红色凹底餐盘内轻放稳立，左手全程保持静止零接触。
- **关键说明**：在原生 PhysX（480 Hz）中以真实扫描瓶件与凹盘运行单手双物抓放；校验全程双瓶压缩接触与对侧夹持力、共同抬升 ≥30 mm 与平移 ≥200 mm、末 2 秒各自独立盘底支撑、自然正手姿态及右手三指 RevoSim MT 触觉（`Perfume + oil`）。

---

<a id="proposal_40_hat_brim"></a>

### 棒球帽空中换握 · Hat Brim Handover (`proposal_40_hat_brim`)

[![棒球帽空中换握](images/tasks/proposal_40_hat_brim.jpg)](images/tasks/proposal_40_hat_brim.jpg)

- **启动命令**：`revobench visualize --task proposal_40_hat_brim`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:13.7](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_40_hat_brim.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Regrip and turn`
- **任务内容**：左手夹住侧放棒球帽帽檐两侧抬离桌面，空中平稳交接给环握帽冠外侧的右手，随后右手独立将帽子翻正并使帽檐朝前轻放于笔记本旁桌面。
- **关键说明**：在原生 PhysX（480 Hz）中以高精度棒球帽与笔记本扫描件完成空中双手换握；校验先抓帽檐后接帽冠、空中双手共持 ≥0.2 s、右手独立翻正（开口与朝向误差 ≤15°）、零碰笔记本及双手同步 RevoSim MT 触觉（`Baseball cap`）。

---

<a id="proposal_43_roll_and_catch"></a>

### 桌面滚球接球 · Roll and Catch (`proposal_43_roll_and_catch`)

[![桌面滚球接球](images/tasks/proposal_43_roll_and_catch.jpg)](images/tasks/proposal_43_roll_and_catch.jpg)

- **启动命令**：`revobench visualize --task proposal_43_roll_and_catch`
- **DTCH**：`D2-T2-C3-H2`
- [下载本任务完整录像 · 0:18.2](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_43_roll_and_catch.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Roll and catch`
- **任务内容**：右手轻推棒球，让球沿桌面从纸巾盒旁滚过。左手张掌截停棒球，待球停稳后抓起，再轻放回桌面。
- **关键说明**：棒球离开右手后、接触左手前须自由滚动至少 150 mm，越过接球区边界的距离须 ≤50 mm。原生 PhysX（480 Hz）还会校验滚动打滑量、抓起前是否停稳，以及是否碰到纸巾盒。双手 RevoSim MT 目标为 `Baseball`。

---

<a id="proposal_50_stamp_notebook"></a>

### 笔记本定点盖印 · Stamp Notebook (`proposal_50_stamp_notebook`)

[![笔记本定点盖印](images/tasks/proposal_50_stamp_notebook.jpg)](images/tasks/proposal_50_stamp_notebook.jpg)

- **启动命令**：`revobench visualize --task proposal_50_stamp_notebook`
- **DTCH**：`D2-T2-C1-H2`
- [下载本任务完整录像 · 0:19.1](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_50_stamp_notebook.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Stamp notebook`
- **任务内容**：右手正手握住木柄印章，依次垂直对准硬皮笔记本封面上的两个目标框压触停留并完整抬离分隔，最后将印章直立放回桌面并撤臂稳停。
- **关键说明**：在原生 PhysX（480 Hz）中以真实扫描印章与笔记本按真实接触事件校验两次盖印（停留 0.3–0.8 s、中心误差 ≤5 mm、yaw 误差 ≤10°、全印面滑移 ≤2 mm）、笔记本位移 ≤10 mm、放回稳停 2 秒及右手三指 RevoSim MT 触觉（`Stamp handle`）。

---

<a id="proposal_52_two_tools_apple"></a>

### 铲勺协作托苹果 · Two Tools Apple (`proposal_52_two_tools_apple`)

[![铲勺协作托苹果](images/tasks/proposal_52_two_tools_apple.jpg)](images/tasks/proposal_52_two_tools_apple.jpg)

- **启动命令**：`revobench visualize --task proposal_52_two_tools_apple`
- **DTCH**：`D2-T3-C4-H2`
- [下载本任务完整录像 · 0:25.6](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_52_two_tools_apple.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Transfer apple`
- **任务内容**：左手握汤勺、右手握锅铲，以铲面从下斜托、勺兜从侧挡护真实红苹果，共同抬高 ≥30 mm 并水平转移 ≥150 mm 送入红色凹盘内，随后撤出两件工具放回桌面。
- **关键说明**：在原生 PhysX（480 Hz）中以真实扫描苹果与凹盘运行双厨具协作搬运；校验运输全程双工具共同承托、机器人零直接触碰苹果、盘内独立稳停 2 秒、自然正手姿态及双手同步 RevoSim MT 触觉（`Spoon + spatula`）。

---

<a id="proposal_55_roller_sponge"></a>

### 擀面杖滚压海绵 · Roller Sponge (`proposal_55_roller_sponge`)

[![擀面杖滚压海绵](images/tasks/proposal_55_roller_sponge.jpg)](images/tasks/proposal_55_roller_sponge.jpg)

- **启动命令**：`revobench visualize --task proposal_55_roller_sponge`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:20.2](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_55_roller_sponge.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Roll over sponge`
- **任务内容**：双手正握整根实木擀面杖两端，将圆柱筒面贴压在真实厨用海绵一端，驱动整根刚体绕自身长轴完成一次前进与一次返回滚压后抬离放回桌面。
- **关键说明**：在原生 PhysX（480 Hz）中以无隐藏轮轴的整根自由刚体擀面杖验证往返各 ≥80% 接触覆盖、纯滚动弧长比 ≈1.0（严禁纯平移打滑）、海绵位移 ≤20 mm、刚性穿透 ≤0.5 mm 及双手十指 RevoSim MT 触觉（`Rolling pin`）。

---

<a id="proposal_58_wipe_plate_faces"></a>

### 持盘擦拭正反面 · Wipe Plate Faces (`proposal_58_wipe_plate_faces`)

[![持盘擦拭正反面](images/tasks/proposal_58_wipe_plate_faces.jpg)](images/tasks/proposal_58_wipe_plate_faces.jpg)

- **启动命令**：`revobench visualize --task proposal_58_wipe_plate_faces`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:38.2](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_58_wipe_plate_faces.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Wipe both faces`
- **任务内容**：左手直接无把手捏持真实陶瓷餐盘盘沿抬离桌面，右手持真实海绵先往返擦拭盘内面三个接触区，随后左手在空中平稳翻盘露底、右手擦拭外底面三个接触区，最终双物正放回桌稳停。
- **关键说明**：在原生 PhysX（480 Hz）中实现零假把手的真实盘沿抓握与空中翻盘擦拭；校验全程离桌五指持续支撑、零撞桌、正反面 6/6 分区带载擦拭行程、终态正放稳停 2 秒及双手同步 RevoSim MT 触觉（`Plate and sponge`）。

---

<a id="proposal_63_ball_plate_level"></a>

### 水平端盘运球 · Ball Plate Level (`proposal_63_ball_plate_level`)

[![水平端盘运球](images/tasks/proposal_63_ball_plate_level.jpg)](images/tasks/proposal_63_ball_plate_level.jpg)

- **启动命令**：`revobench visualize --task proposal_63_ball_plate_level`
- **DTCH**：`D2-T3-C4-H1`
- [下载本任务完整录像 · 0:17.2](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_63_ball_plate_level.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Carry the plate`
- **任务内容**：双手分别抓住陶瓷餐盘两侧的盘沿，水平端起餐盘，搬到杯垫旁放下。盘中的高尔夫球可自由滚动，双手不得碰球。
- **关键说明**：餐盘须在离桌高度 ≥40 mm 的条件下水平搬运至少 200 mm。球心相对盘心的水平偏移不得超过餐盘有效半径的 50%。原生 PhysX（480 Hz）还会校验落盘后是否稳停 2 秒。双手 RevoSim MT 目标为 `Plate rim`。

---

<a id="proposal_65_book_ramp_ball"></a>

### 搭书本斜坡滚球 · Book Ramp Ball (`proposal_65_book_ramp_ball`)

[![搭书本斜坡滚球](images/tasks/proposal_65_book_ramp_ball.jpg)](images/tasks/proposal_65_book_ramp_ball.jpg)

- **启动命令**：`revobench visualize --task proposal_65_book_ramp_ball`
- **DTCH**：`D2-T2-C2-H2`
- [下载本任务完整录像 · 0:20.9](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_65_book_ramp_ball.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Build ramp and roll`
- **任务内容**：左手拿起真实硬皮书将一侧搭靠在汤罐顶部形成面向托盘的自支撑斜坡，随后右手将自由高尔夫球轻放于斜坡高端并松手，让球仅靠重力滚下书本斜坡稳落托盘内。
- **关键说明**：在原生 PhysX（480 Hz）中基于四件真实扫描物实现自主搭坡与重力滚球；校验斜坡撤手自支撑、球在无外力接触下纯重力滚落入盘、终态静置 2 秒、自然手姿及双手 RevoSim MT 触觉（`Book + golf ball`）。

---

<a id="proposal_71_meter_dice_cup"></a>

### 单手量杯逐颗倒骰子 · Meter Dice Cup (`proposal_71_meter_dice_cup`)

[![单手量杯逐颗倒骰子](images/tasks/proposal_71_meter_dice_cup.jpg)](images/tasks/proposal_71_meter_dice_cup.jpg)

- **启动命令**：`revobench visualize --task proposal_71_meter_dice_cup`
- **DTCH**：`D2-T3-C2-H2`
- [下载本任务完整录像 · 0:43.5](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_71_meter_dice_cup.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Pour one at a time`
- **任务内容**：右手将三颗真实骰子逐一装入桌面空心蓝色量杯，随后左手握持杯壁抬至红色餐盘上方，通过三次受控倾倒与腕部回正停顿逐颗倒出三颗骰子，最终将空杯直立放回桌面。
- **关键说明**：在原生 PhysX（480 Hz）中以真实空心杯扫描体校验逐颗装杯、每次仅单颗出杯且间隔 ≥0.3 s、出杯间伴随杯体与手腕同步回正停顿、手指零伸入杯腔、终态静置 2 秒及 RevoSim MT 触觉（`Cup + dice`）。

---

<a id="proposal_72_cup_to_cup_ball"></a>

### 双手双杯倒球 · Cup to Cup Ball (`proposal_72_cup_to_cup_ball`)

[![双手双杯倒球](images/tasks/proposal_72_cup_to_cup_ball.jpg)](images/tasks/proposal_72_cup_to_cup_ball.jpg)

- **启动命令**：`revobench visualize --task proposal_72_cup_to_cup_ball`
- **DTCH**：`D2-T2-C3-H2`
- [下载本任务完整录像 · 0:18.1](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_72_cup_to_cup_ball.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Pour golf ball`
- **任务内容**：左手直接环抱装有自由高尔夫球的蓝杯外壁、右手环抱空橙杯外壁，双杯同时抬离桌面并拉近杯沿，倾斜蓝杯将球平稳倒入橙杯后双杯回正直立放回桌面。
- **关键说明**：在原生 PhysX（480 Hz）中实现零假把手的双杯空中倒球；校验球零碰手/零碰桌且两杯零碰撞、接收时实扫杯沿间距 <30 mm、球经蓝杯内壁真实滚动出杯并稳落橙杯底部静置 2 秒，以及双手同步 RevoSim MT 触觉（`Blue + orange cups`）。

---

<a id="proposal_75_can_pyramid"></a>

### 横放罐头金字塔 · Can Pyramid (`proposal_75_can_pyramid`)

[![横放罐头金字塔](images/tasks/proposal_75_can_pyramid.jpg)](images/tasks/proposal_75_can_pyramid.jpg)

- **启动命令**：`revobench visualize --task proposal_75_can_pyramid`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 0:24.0](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_75_can_pyramid.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Stack cans`
- **任务内容**：先将两只真实扫描汤罐水平并排摆放在平坦桌面作为底座，再将第三只横放罐头平稳放进两只底罐之间的马鞍槽位，搭成自支撑的 2+1 金字塔。
- **关键说明**：在原生 PhysX（480 Hz）平坦桌面零挡块条件下校验上罐同时由两只底罐正向承托、上罐零触桌、轴线夹角均 <10°、双手撤离后自由静置 **3.0 秒**及 RevoSim MT 触觉（`Soup cans`）。

---

<a id="proposal_76_utensil_safe_handover"></a>

### 餐刀手柄安全交接 · Utensil Safe Handover (`proposal_76_utensil_safe_handover`)

[![餐刀手柄安全交接](images/tasks/proposal_76_utensil_safe_handover.jpg)](images/tasks/proposal_76_utensil_safe_handover.jpg)

- **启动命令**：`revobench visualize --task proposal_76_utensil_safe_handover`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:17.8](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_76_utensil_safe_handover.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Hand over knife safely`
- **任务内容**：右手严格抓持红木餐刀手柄抬起并递向左手；左手先在手柄另一段建立稳固对握承力后右手再松开，随后左手将餐刀稳妥放进真实扫描托盘内（刀尖朝向盘内）并撤臂稳停。
- **关键说明**：在原生 PhysX（480 Hz）中校验全 66 链路零触碰刀刃与刀尖、空中双手手柄连续共持约 0.95 s、刀尖朝内稳放盘底静置 2 秒、自然正手姿态及双手同步 RevoSim MT 触觉（`Knife handle`）。

---

<a id="proposal_91_loaded_skillet_support"></a>

### 双手稳托装柠檬平底锅 · Loaded Skillet Support (`proposal_91_loaded_skillet_support`)

[![双手稳托装柠檬平底锅](images/tasks/proposal_91_loaded_skillet_support.jpg)](images/tasks/proposal_91_loaded_skillet_support.jpg)

- **启动命令**：`revobench visualize --task proposal_91_loaded_skillet_support`
- **DTCH**：`D2-T3-C3-H1`
- [下载本任务完整录像 · 0:16.8](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/proposal_91_loaded_skillet_support.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Move loaded skillet`
- **任务内容**：右手握住平底锅长柄，左手托住锅身外侧下沿，双手将装有柠檬的锅搬到石质杯垫上，待杯垫承重后再松手撤臂。
- **关键说明**：双手须共同承重，水平搬运至少 200 mm，锅身最大倾角须 ≤3°。柠檬与锅心的水平距离不得超过锅内半径的 50%，且不得碰到机器人或桌面。原生 PhysX（480 Hz）还会校验落锅后是否稳停 2 秒。双手 RevoSim MT 目标为 `Skillet`。

---

<a id="pull_jenga_block"></a>

### 抽积木叠高 · Pull Jenga Block (`pull_jenga_block`)

[![抽积木叠高](images/tasks/pull_jenga_block.jpg)](images/tasks/pull_jenga_block.jpg)

- **启动命令**：`revobench visualize --task pull_jenga_block`
- **DTCH**：`D1-T3-C3-H3`
- [下载 Blender 视频 · 1.5× · 17.88 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/05_pull_jenga_block__home.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Probe` → `Extract` → `Stack`
- **任务内容**：右手食指试探并推出积木塔中松动的一块，左手将其平稳抽出并立放到塔顶。
- **关键说明**：三步双手协同 PhysX 精细接触技能，校验试探推出、抽出与堆叠全过程不倒塔。

---

<a id="rotate_knob"></a>

### 旋转弹簧旋钮 · Rotate Knob (`rotate_knob`)

[![旋转弹簧旋钮](images/tasks/rotate_knob.jpg)](images/tasks/rotate_knob.jpg)

- **启动命令**：`revobench visualize --task rotate_knob`
- **DTCH**：`D2-T3-C1-H1`
- [下载本任务完整录像 · 0:13.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/rotate_knob.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Turn Knob`
- **任务内容**：夹住控制面板上的旋钮并旋转至目标角度，松手后由内部弹簧自动回位。
- **关键说明**：带弹簧回位关节的单步 PhysX 接触技能，校验旋转到位与松手复原。

---

<a id="slide_utility_knife"></a>

### 推拉美工刀 · Slide Utility Knife (`slide_utility_knife`)

[![推拉美工刀](images/tasks/slide_utility_knife.jpg)](images/tasks/slide_utility_knife.jpg)

- **启动命令**：`revobench visualize --task slide_utility_knife`
- **DTCH**：`D3-T2-C3-H1`
- [下载本任务完整录像 · 0:11.4](https://github.com/BrainCoTech/RevoBench/releases/download/tabletop-skills-20261226/slide_utility_knife.mp4) · [25 项桌面操作合辑](TASK_VIDEOS.md#tabletop-skills)
- **Skills**：`Extend and Retract`
- **任务内容**：左手在桌面上稳住美工刀外壳，右手拇指推动滑块伸出刀片，再将滑块拉回，收起刀片。
- **关键说明**：刀片滑轨的总行程为 80 mm。按总行程计算，刀片最大伸出量须 ≥80%，收回后剩余伸出量须 ≤10%。原生 PhysX（480 Hz）还会校验右手拇指指腹是否持续对滑块施力。双手 RevoSim MT 目标为 `Grip + slider`。

---

<a id="solve_burr_puzzle"></a>

### 拆解鲁班锁 · Solve Burr Puzzle (`solve_burr_puzzle`)

[![拆解鲁班锁](images/tasks/solve_burr_puzzle.jpg)](images/tasks/solve_burr_puzzle.jpg)

- **启动命令**：`revobench visualize --task solve_burr_puzzle`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:51.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/solve_burr_puzzle.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Brace` → `Pull Key` → `Park Key` → `Lift Post`
- **任务内容**：从六件式鲁班锁中依次取出两根相互咬合的锁件。先将横向锁条抽出并放入托盘长槽，再将竖直锁柱提起并放入托盘方孔。
- **关键说明**：两根锁件各自入槽即完成任务。其余四根木条保留在原位，组成的核心须全程保持稳定。

---

<a id="sop_lab_pipetting"></a>

### 实验室移液器按压 · SOP Lab Pipetting (`sop_lab_pipetting`)

[![实验室移液器按压](images/tasks/sop_lab_pipetting.jpg)](images/tasks/sop_lab_pipetting.jpg)

- **启动命令**：`revobench visualize --task sop_lab_pipetting`
- **DTCH**：`D3-T2-C1-H2`
- [下载本任务完整录像 · 0:31.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/sop_lab_pipetting.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pick Up` → `Press` → `Dock`
- **任务内容**：取出移液器后，`Press` 让拇指先在试剂瓶口按压柱塞，再在样品管盖上方约 6 毫米处按压一次。`Dock` 将移液器竖直放回支架并松手。
- **关键说明**：两处均为空载按压，须分别确认柱塞按下并回弹，全程不得碰触实验器皿。任务不模拟液体，松手后移液器须在支架中停稳。

---

<a id="stack_blocks"></a>

### 积木叠放 · Stack Blocks (`stack_blocks`)

[![积木叠放](images/tasks/stack_blocks.jpg)](images/tasks/stack_blocks.jpg)

- **启动命令**：`revobench visualize --task stack_blocks`
- **DTCH**：`D1-T2-C1-H2`
- [下载 Blender 视频 · 1.5× · 19.62 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/18_stack_blocks__coast.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Stack Cube` → `Add Cylinder`
- **任务内容**：先夹起方块叠放到基础块上，再将圆柱平稳叠放到方块顶部。
- **关键说明**：两步 PhysX 接触堆叠技能，按步解锁并在方块与圆柱间自动切换触觉目标。

---

<a id="swap_dslr_lens"></a>

### 单反相机换镜头 · Swap DSLR Lens (`swap_dslr_lens`)

[![单反相机换镜头](images/tasks/swap_dslr_lens.jpg)](images/tasks/swap_dslr_lens.jpg)

- **启动命令**：`revobench visualize --task swap_dslr_lens`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:38.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/swap_dslr_lens.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Remove 50mm` → `Mount 85mm`
- **任务内容**：左手扶稳单反机身，右手旋下 50 mm 镜头放回托座，再拿起 85 mm 镜头对准卡口装入并旋紧。
- **关键说明**：两步双手协同 PhysX 卡口换装技能，左右手分别跟踪机身与当前操作镜头（`Camera + 50mm` → `Camera + 85mm`）。

---

<a id="type_text"></a>

### 键盘打字 · Type Text (`type_text`)

[![键盘打字](images/tasks/type_text.jpg)](images/tasks/type_text.jpg)

- **启动命令**：`revobench visualize --task type_text`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 0:15.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261227/type_text.mp4) · [27 项查看器任务](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`文本框` → `Type`
- **任务内容**：在输入框中输入任意文本并点击 **Type**，机器人双手按压桌面实体键盘，每次按键实时显示在场景显示器上。
- **关键说明**：带自由文本输入的 PhysX 按键技能，逐键物理按压触发并在仿真屏幕同步输出。

---

<a id="wooden_labyrinth"></a>

### 木制迷宫运钢珠 · Wooden Labyrinth (`wooden_labyrinth`)

[![木制迷宫运钢珠](images/tasks/wooden_labyrinth.jpg)](images/tasks/wooden_labyrinth.jpg)

- **启动命令**：`revobench visualize --task wooden_labyrinth`
- **DTCH**：`D2-T3-C4-H2`
- [下载 Blender 视频 · 1.5× · 23.29 s](https://github.com/BrainCoTech/RevoBench/releases/download/blender-25-1.5x-20261223/04_wooden_labyrinth__fossil_hall.mp4) · [24 条 Blender 视频](TASK_VIDEOS.md#blender-25)
- **Skills**：`Lift Board` → `Guide Marble` → `Set Down`
- **任务内容**：双手托起木制迷宫板，连续调整倾斜角度引导钢珠沿迷宫滚到终点，再将迷宫平稳放回桌面。
- **关键说明**：三步双手协同 PhysX 连续平衡技能，依靠真实钢珠与迷宫槽壁的碰撞滚动完成引导。
