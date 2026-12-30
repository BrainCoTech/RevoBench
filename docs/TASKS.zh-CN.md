# RevoBench 任务与技能总览

[English](TASKS.md) | **简体中文** · [← 返回 README](../README.zh-CN.md)

RevoBench 当前共内置 **101 个 Isaac Sim 交互式场景**，每个场景均配有内置 **Skills**，并支持头部/双腕相机与 RevoSim MT 实时触觉反馈。各任务的能力编码见[任务能力分类与 DTCH 评分规范](TASK_TAXONOMY.md)。

101 项任务均有缩略图。原有 76 项附[原生查看器录像](TASK_VIDEOS.md#viewer-skills)，新增 25 项仅附预览图和任务目标。预览图不能证明动作已通过物理验收。三项乐器录像的立体声音轨由仿真接触数据离线合成。早期视频另见 [Blender 历史存档](TASK_VIDEOS.md#blender-25)。

> **使用说明**：运行 `revobench visualize --task <task_id>`，或在查看器右侧按字母排序的 **Scene** 下拉菜单中选择场景。多步技能会在上一步成功后自动启用下一步按钮；支持 **Run All** / **Finish All** 的场景可一键连续完成或中途续跑。随时可用鼠标 **Direct Control** 接管，或点击 **Reset** 恢复初始布局。除 `beanbag_toss` 由 MuJoCo 以 480 Hz 求解接触并在 Isaac Sim 中显示外，其余所有场景均在本地 Isaac Sim 5.1.0 PhysX 中运行。

## 任务索引

| # | 任务 | Task ID | DTCH | Skills |
| ---: | --- | --- | --- | --- |
| 1 | [安装内存和显卡并开机 · Install Desktop Memory and GPU](#assemble_desktop_gpu) | `assemble_desktop_gpu` | `D2-T2-C3-H3` | `Desktop GPU` |
| 2 | [装配并转动三个齿轮 · Assemble a Gear Train](#assemble_gears) | `assemble_gears` | `D1-T2-C1-H2` | `Three gears` |
| 3 | [三工位装配 · Assembly Bench](#assembly_bench) | `assembly_bench` | `D3-T3-C2-H2` | `Thread Nut`、`Mesh Gear`、`Insert Plug`（可任意顺序） |
| 4 | [夹面包 · Bakery Tongs](#bakery_tongs) | `bakery_tongs` | `D3-T2-C1-H2` | `Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs` |
| 5 | [双手沙包抛接 · Beanbag Toss](#beanbag_toss) | `beanbag_toss` | `D2-T3-C4-H2` | `Continuous Toss`、`Left → Right`、`Right → Left`、`Pick Up L`、`Pick Up R` |
| 6 | [夹馒头称重 · Bun Weighing](#bun_weighing) | `bun_weighing` | `D3-T2-C1-H2` | `Target (g)`（`12` / `24` / `36` / `50`）→ `Execute`、`Add One`、`Remove One` |
| 7 | [双手端铸铁锅 · Carry Dutch Oven](#carry_dutch_oven) | `carry_dutch_oven` | `D2-T2-C3-H1` | `Carry Pot` |
| 8 | [用筷子夹起寿司并端碟接应 · Chopsticks and Saucer](#chopsticks_transfer) | `chopsticks_transfer` | `D3-T3-C4-H2` | `Chopsticks and raised saucer` |
| 9 | [拧咖啡机手柄 · Coffee Handle Turn](#coffee_handle_turn) | `coffee_handle_turn` | `D2-T2-C3-H2` | `Unlock & Relock` |
| 10 | [指背翻币与双手抛接 · Coin Roll](#coin_roll) | `coin_roll` | `D4-T3-C4-H2` | `Left Hand` / `Right Hand` + `Roll Left`、`Roll Right`、`Toss to L`、`Toss to R` |
| 11 | [大提琴前奏曲 · Concert Cello](#concert_cello) | `concert_cello` | `D3-T3-C4-H2` | `Bach · BWV 1007` |
| 12 | [音乐会竖琴卡农 · Concert Harp](#concert_harp) | `concert_harp` | `D3-T3-C2-H2` | `Play Canon in D` |
| 13 | [单手魔方还原 · Cube · Single Hand](#cube_reorient) | `cube_reorient` | `D4-T3-C1-H4` | `Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve` |
| 14 | [分发3张扑克牌 · Deal 3 playing cards](#daily_tabletop_deal_playing_cards) | `daily_tabletop_deal_playing_cards` | `D1-T3-C1-H1` | `Deal 3 playing cards` |
| 15 | [刷杯子内侧 · Scrub Cup Interior](#daily_tabletop_scrub_cup_interior) | `daily_tabletop_scrub_cup_interior` | `D2-T3-C3-H2` | `Scrub cup interior` |
| 16 | [桌面扫垃圾入簸箕 · Sweep Waste Into Dustpan](#daily_tabletop_sweep_waste_into_dustpan) | `daily_tabletop_sweep_waste_into_dustpan` | `D2-T3-C3-H2` | `Sweep into Pan` |
| 17 | [双手拧开塑料瓶盖 · Unscrew Bottle Cap](#daily_tabletop_unscrew_bottle_cap) | `daily_tabletop_unscrew_bottle_cap` | `D2-T3-C3-H2` | `Unscrew bottle cap` |
| 18 | [合书并整理书架 · Desk Books](#desk_books) | `desk_books` | `D1-T2-C3-H2` | `Run All` / `Finish All` 或 `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine` |
| 19 | [收纳茶具并挂杯 · Desk Cup](#desk_cup) | `desk_cup` | `D2-T2-C1-H2` | `Run All` / `Finish All` 或 `Store Scoop` → `Remove Lid` → `Hang Cup` |
| 20 | [开抽屉收纳文具 · Desk Drawer](#desk_drawer) | `desk_drawer` | `D1-T2-C2-H2` | `Run All` / `Finish All` 或 `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer` |
| 21 | [折眼镜并入盒 · Desk Glasses](#desk_glasses) | `desk_glasses` | `D2-T2-C3-H2` | `Run All` / `Finish All` 或 `Fold Temples` → `Store Glasses` |
| 22 | [桌面整理并关灯 · Desk Organization](#desk_organization) | `desk_organization` | `D1-T2-C2-H2` | `Run All` / `Finish All` 或 `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off` |
| 23 | [盖笔帽并分类插笔 · Desk Pens](#desk_pens) | `desk_pens` | `D1-T2-C3-H2` | `Run All` / `Finish All` 或 `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen` |
| 24 | [DJ 打碟 · DJ Turntable](#dj_turntable) | `dj_turntable` | `D1-T2-C2-H2` | `DJ Set` |
| 25 | [双手骰子翻面 · Double Dice Reorient](#double_dice_reorient) | `double_dice_reorient` | `D4-T3-C2-H1` | `Left`（`1`–`6`）、`Right`（`1`–`6`）→ `Turn` |
| 26 | [架子鼓摇滚律动 · Drumkit](#drumkit) | `drumkit` | `D2-T3-C2-H2` | `Rock Groove` |
| 27 | [电动螺丝刀拧螺丝 · Fasten Screw](#fasten_screw) | `fasten_screw` | `D3-T3-C1-H2` | `Pick Up` → `Fasten` → `Dock` |
| 28 | [展开并重新折叠手机 · Unfold and Refold a Phone](#fold_phone) | `fold_phone` | `D2-T2-C3-H2` | `Fold phone` |
| 29 | [文件夹收笔 · Folder Store Pen](#folder_store_pen) | `folder_store_pen` | `D1-T2-C2-H3` | `Lift Pen` → `Open` → `Store Pen` → `Close` |
| 30 | [桌面冰箱取饮料 · Fridge Drinks](#fridge_drinks) | `fridge_drinks` | `D2-T2-C2-H2` | `Open Door` → `Take Orange` → `Take Lime` → `Close Door` |
| 31 | [双手装水果 · Fruit Basket](#fruit_basket) | `fruit_basket` | `D1-T1-C2-H1` | `Fill Basket` |
| 32 | [锤子敲钉子 · Hammer](#hammer) | `hammer` | `D2-T2-C1-H1` | `Pick Up Hammer` → `Drive Nail` |
| 33 | [执笔书写“强脑科技” · Write Four Chinese Characters](#hanzi_pen_writing) | `hanzi_pen_writing` | `D2-T2-C1-H2` | `Writing pen` |
| 34 | [方销插入 · Insert Peg](#insert_peg) | `insert_peg` | `D1-T2-C1-H1` | `Insert Peg` |
| 35 | [插笔入筒 · Insert Pen](#insert_pen) | `insert_pen` | `D1-T1-C1-H1` | `Insert Pen` |
| 36 | [移液管插入容器 · Insert Pipette](#insert_pipette) | `insert_pipette` | `D2-T2-C1-H1` | `Insert Pipette` |
| 37 | [安装内存条并开机 · Install DIMM Power On](#install_dimm_power_on) | `install_dimm_power_on` | `D1-T2-C3-H2` | `Install DIMM` → `Power On` |
| 38 | [右手正握提壶倾倒 · Pour from a Kettle](#kettle_pour) | `kettle_pour` | `D2-T3-C1-H2` | `Kettle crossbar` |
| 39 | [锅中取菜装碗 · Kitchen](#kitchen) | `kitchen` | `D2-T3-C3-H2` | `Serve from Wok` |
| 40 | [竖起双提手搬篮子 · Lift a Basket by Its Handles](#lift_basket) | `lift_basket` | `D2-T2-C3-H2` | `Raise the handles and move a basket` |
| 41 | [提水桶 · Lift Bucket](#lift_bucket) | `lift_bucket` | `D1-T2-C1-H2` | `Carry Bucket` |
| 42 | [双手搬纸箱 · Lift Carton](#lift_carton) | `lift_carton` | `D1-T3-C3-H1` | `Refresh Target`、`Move Carton` |
| 43 | [提水壶盖 · Lift Kettle Lid](#lift_kettle_lid) | `lift_kettle_lid` | `D2-T2-C1-H2` | `Lift Lid` → `Lower Lid` |
| 44 | [提锅盖 · Lift Pot Lid](#lift_pot_lid) | `lift_pot_lid` | `D2-T2-C1-H2` | `Lift Lid` → `Lower Lid` |
| 45 | [制作汉堡 · Make Burger](#make_burger) | `make_burger` | `D1-T1-C2-H2` | `Run All` / `Finish All` 或 `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top` |
| 46 | [书架取书并摊开 · Open Book](#open_book) | `open_book` | `D1-T2-C3-H2` | `Take Book` → `Set Down` → `Open` |
| 47 | [落地冰箱开门 · Open Fridge](#open_fridge) | `open_fridge` | `D2-T2-C1-H1` | `Open Fridge` |
| 48 | [打开笔记本电脑 · Open a Laptop](#open_laptop) | `open_laptop` | `D1-T2-C1-H1` | `Laptop lid and base` |
| 49 | [开合订书机 · Open Stapler](#open_stapler) | `open_stapler` | `D2-T2-C3-H2` | `Open` → `Load Strip` → `Close` |
| 50 | [单手开合剪刀 · Open and Close Scissors](#operate_scissors) | `operate_scissors` | `D3-T2-C1-H1` | `Scissor handles` |
| 51 | [单手转笔 · Pen Spin](#pen_spin) | `pen_spin` | `D4-T3-C1-H1` | `Grasp & Start`、`Forward`、`Reverse`、`Stop` |
| 52 | [插充电插头 · Plug Charger](#plug_charger) | `plug_charger` | `D1-T2-C1-H1` | `Plug In` |
| 53 | [电钻对准作业 · Power Drill](#power_drill) | `power_drill` | `D2-T2-C1-H2` | `Pick Up Drill` → `Align` → `Put Back` |
| 54 | [从碗中舀球入盘 · Scoop a Golf Ball from a Bowl](#proposal_02_spoon_ball) | `proposal_02_spoon_ball` | `D2-T2-C1-H1` | `Spoon, bowl and ball` |
| 55 | [用钳子夹螺母入盒 · Move a Nut with Pliers](#proposal_03_pliers_nut) | `proposal_03_pliers_nut` | `D3-T3-C1-H1` | `Pliers and nut` |
| 56 | [擦黑板 · Erase Board](#proposal_05_erase_board) | `proposal_05_erase_board` | `D2-T3-C3-H2` | `Erase board` |
| 57 | [叉铲翻面包 · Turn Bread](#proposal_07_turn_bread) | `proposal_07_turn_bread` | `D2-T3-C4-H2` | `Turn bread` |
| 58 | [托稳托盘并交换两罐的位置 · Exchange Loads on a Tray](#proposal_100_balanced_tray_exchange) | `proposal_100_balanced_tray_exchange` | `D2-T3-C4-H3` | `Tray exchange` |
| 59 | [单手调整遥控器朝向 · Reorient a Remote in Hand](#proposal_15_remote_regrasp) | `proposal_15_remote_regrasp` | `D4-T3-C1-H1` | `Remote in hand` |
| 60 | [抽出书下毛笔 · Extract Brushpen](#proposal_16_extract_brushpen) | `proposal_16_extract_brushpen` | `D2-T3-C3-H2` | `Extract brushpen` |
| 61 | [双手分离嵌套杯 · Separate Nested Cups](#proposal_21_separate_nested_cups) | `proposal_21_separate_nested_cups` | `D2-T3-C3-H1` | `Separate nested cups` |
| 62 | [异形拼块入框 · Pack Tetris](#proposal_24_pack_tetris) | `proposal_24_pack_tetris` | `D2-T2-C2-H2` | `Pack pieces` |
| 63 | [试管架换位 · Reindex Tubes](#proposal_27_reindex_tubes) | `proposal_27_reindex_tubes` | `D1-T2-C1-H3` | `Swap tubes` |
| 64 | [L 块过窄缝 · Extract L Piece](#proposal_28_extract_l_piece) | `proposal_28_extract_l_piece` | `D2-T1-C1-H1` | `Turn through gap` |
| 65 | [抽底书稳闹钟 · Extract Bottom Book](#proposal_31_bottom_book) | `proposal_31_bottom_book` | `D2-T3-C3-H3` | `Unload and pull` |
| 66 | [从狭缝中取出电池 · Retrieve a Battery from a Gap](#proposal_33_battery_gap) | `proposal_33_battery_gap` | `D1-T2-C1-H1` | `Battery in the gap` |
| 67 | [单手一次抓双瓶 · Two Bottles One Grasp](#proposal_38_two_bottles_one_grasp) | `proposal_38_two_bottles_one_grasp` | `D3-T2-C1-H1` | `Move both bottles` |
| 68 | [空中交接哑铃 · Dumbbell Handover](#proposal_39_handoff_dumbbell) | `proposal_39_handoff_dumbbell` | `D2-T3-C3-H2` | `Hand over a dumbbell` |
| 69 | [棒球帽空中换握 · Hat Brim Handover](#proposal_40_hat_brim) | `proposal_40_hat_brim` | `D2-T3-C3-H2` | `Regrip and turn` |
| 70 | [桌面滚球接球 · Roll and Catch](#proposal_43_roll_and_catch) | `proposal_43_roll_and_catch` | `D2-T2-C3-H2` | `Roll and catch` |
| 71 | [笔记本定点盖印 · Stamp Notebook](#proposal_50_stamp_notebook) | `proposal_50_stamp_notebook` | `D2-T2-C1-H2` | `Stamp notebook` |
| 72 | [铲勺协作托苹果 · Two Tools Apple](#proposal_52_two_tools_apple) | `proposal_52_two_tools_apple` | `D2-T3-C4-H2` | `Transfer apple` |
| 73 | [擀面杖滚压海绵 · Roller Sponge](#proposal_55_roller_sponge) | `proposal_55_roller_sponge` | `D2-T3-C3-H2` | `Roll over sponge` |
| 74 | [持盘擦拭正反面 · Wipe Plate Faces](#proposal_58_wipe_plate_faces) | `proposal_58_wipe_plate_faces` | `D2-T3-C3-H3` | `Wipe both faces` |
| 75 | [水平端盘运球 · Ball Plate Level](#proposal_63_ball_plate_level) | `proposal_63_ball_plate_level` | `D2-T3-C4-H1` | `Carry the plate` |
| 76 | [搭书本斜坡滚球 · Book Ramp Ball](#proposal_65_book_ramp_ball) | `proposal_65_book_ramp_ball` | `D2-T2-C2-H2` | `Build ramp and roll` |
| 77 | [用盘盖碗并翻转 · Invert a Covered Bowl](#proposal_68_invert_bowl_plate) | `proposal_68_invert_bowl_plate` | `D2-T3-C4-H2` | `Bowl and cover plate` |
| 78 | [单手量杯逐颗倒骰子 · Meter Dice Cup](#proposal_71_meter_dice_cup) | `proposal_71_meter_dice_cup` | `D2-T3-C2-H2` | `Pour one at a time` |
| 79 | [双手双杯倒球 · Cup to Cup Ball](#proposal_72_cup_to_cup_ball) | `proposal_72_cup_to_cup_ball` | `D2-T2-C3-H2` | `Pour golf ball` |
| 80 | [横放罐头金字塔 · Can Pyramid](#proposal_75_can_pyramid) | `proposal_75_can_pyramid` | `D1-T2-C2-H2` | `Stack cans` |
| 81 | [餐刀手柄安全交接 · Utensil Safe Handover](#proposal_76_utensil_safe_handover) | `proposal_76_utensil_safe_handover` | `D2-T3-C3-H2` | `Hand over knife safely` |
| 82 | [从桌边捏起餐盘 · Retrieve a Plate at the Table Edge](#proposal_88_edge_plate_retrieve) | `proposal_88_edge_plate_retrieve` | `D4-T3-C1-H2` | `Edge plate rim` |
| 83 | [双手稳托装柠檬平底锅 · Loaded Skillet Support](#proposal_91_loaded_skillet_support) | `proposal_91_loaded_skillet_support` | `D2-T3-C3-H1` | `Move loaded skillet` |
| 84 | [抽积木叠高 · Pull Jenga Block](#pull_jenga_block) | `pull_jenga_block` | `D2-T3-C3-H3` | `Probe` → `Extract` → `Stack` |
| 85 | [室内高尔夫推杆 · Putt Golf Ball](#putt_golf_ball) | `putt_golf_ball` | `D2-T3-C3-H2` | `Bimanual golf putt` |
| 86 | [旋转弹簧旋钮 · Rotate Knob](#rotate_knob) | `rotate_knob` | `D2-T3-C1-H1` | `Turn Knob` |
| 87 | [转动管盖并复位 · Turn and Return a Tube Cap](#rotate_tube_cap) | `rotate_tube_cap` | `D2-T2-C3-H1` | `Rotate and return cap` |
| 88 | [用手动棘轮拧螺钉 · Ratchet Screwdriving](#screwdriving) | `screwdriving` | `D2-T3-C1-H1` | `Tighten a screw with a manual ratchet` |
| 89 | [推拉美工刀 · Slide Utility Knife](#slide_utility_knife) | `slide_utility_knife` | `D3-T2-C3-H1` | `Extend and Retract` |
| 90 | [拆解鲁班锁 · Solve Burr Puzzle](#solve_burr_puzzle) | `solve_burr_puzzle` | `D2-T3-C3-H3` | `Brace` → `Pull Key` → `Park Key` → `Lift Post` |
| 91 | [三环汉诺塔 · Tower of Hanoi](#solve_hanoi) | `solve_hanoi` | `D1-T2-C2-H4` | `Solve Hanoi` |
| 92 | [实验室移液器按压 · SOP Lab Pipetting](#sop_lab_pipetting) | `sop_lab_pipetting` | `D3-T2-C1-H2` | `Pick Up` → `Press` → `Dock` |
| 93 | [更换故障模块并复测 · Replace and Retest a Module](#sop_module_repair) | `sop_module_repair` | `D3-T3-C3-H4` | `SOP module repair` |
| 94 | [扫码、盖章与封盒发运 · Scan, Stamp and Dispatch a Parcel](#sop_qc_packaging) | `sop_qc_packaging` | `D3-T2-C3-H3` | `Scan, stamp and dispatch a parcel` |
| 95 | [积木叠放 · Stack Blocks](#stack_blocks) | `stack_blocks` | `D1-T2-C1-H2` | `Stack Cylinder` → `Stack Cube` |
| 96 | [单反相机换镜头 · Swap DSLR Lens](#swap_dslr_lens) | `swap_dslr_lens` | `D2-T3-C3-H3` | `Remove 50mm` → `Mount 85mm` |
| 97 | [细绳系牛结 · Tie Cow Hitch](#tie_cow_hitch) | `tie_cow_hitch` | `D2-T3-C4-H3` | `Tie cow hitch` |
| 98 | [双手搬运装有食物的托盘 · Carry a Loaded Tray](#tray_carry) | `tray_carry` | `D2-T3-C3-H1` | `Tray and food` |
| 99 | [键盘打字 · Type Text](#type_text) | `type_text` | `D1-T2-C2-H2` | `文本框` → `Type` |
| 100 | [双手展长竹帘 · Unroll Bamboo Mat](#unroll_bamboo_mat) | `unroll_bamboo_mat` | `D2-T3-C3-H2` | `Unroll bamboo mat` |
| 101 | [木制迷宫运钢珠 · Wooden Labyrinth](#wooden_labyrinth) | `wooden_labyrinth` | `D2-T3-C4-H2` | `Lift Board` → `Guide Marble` → `Set Down` |

## 全部任务详情

---

<a id="assemble_desktop_gpu"></a>

### 安装内存和显卡并开机 · Install Desktop Memory and GPU (`assemble_desktop_gpu`)

[![安装内存和显卡并开机](images/tasks/assemble_desktop_gpu.jpg)](images/tasks/assemble_desktop_gpu.jpg)

- **启动命令**：`revobench visualize --task assemble_desktop_gpu`
- **DTCH**：`D2-T2-C3-H3`
- **Skills**：`Desktop GPU`
- **任务内容** 先插好内存条，再双手对准插槽压入显卡，最后按下电源键。
- **关键说明** 开机前后都检查显卡连接器两端的插入深度，同时检查内存条是否松脱。

---

<a id="assemble_gears"></a>

### 装配并转动三个齿轮 · Assemble a Gear Train (`assemble_gears`)

[![装配并转动三个齿轮](images/tasks/assemble_gears.jpg)](images/tasks/assemble_gears.jpg)

- **启动命令**：`revobench visualize --task assemble_gears`
- **DTCH**：`D1-T2-C1-H2`
- **Skills**：`Three gears`
- **任务内容** 把三个齿轮分别套到对应的轴上，再转动主动轮，带动另外两个齿轮。
- **关键说明** 松手后检查三个齿轮是否就座，再检查从动轮的转向和传动比。

---

<a id="assembly_bench"></a>

### 三工位装配 · Assembly Bench (`assembly_bench`)

[![三工位装配](images/tasks/assembly_bench.jpg)](images/tasks/assembly_bench.jpg)

- **启动命令**：`revobench visualize --task assembly_bench`
- **DTCH**：`D3-T3-C2-H2`
- [下载本任务完整录像 · 0:50.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/assembly_bench.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Thread Nut`、`Mesh Gear`、`Insert Plug`（可任意顺序）
- **任务内容**：三个工位可按任意顺序操作。左手拇指和食指搓转螺母，右手把 40 齿中间齿轮装到两侧齿轮之间，并按键槽方向插入插头。
- **关键说明**：螺母每转前进 4 毫米，分两段完成 32 次带载搓转。已装好的工件留在原位，双手 RevoSim MT 触觉目标随所选工位切换。

---

<a id="bakery_tongs"></a>

### 夹面包 · Bakery Tongs (`bakery_tongs`)

[![夹面包](images/tasks/bakery_tongs.jpg)](images/tasks/bakery_tongs.jpg)

- **启动命令**：`revobench visualize --task bakery_tongs`
- **DTCH**：`D3-T2-C1-H2`
- [下载本任务完整录像 · 0:41.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/bakery_tongs.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs`
- **任务内容**：右手拿起弹簧夹，先夹取表面有切口的面包，再夹取芝麻面包，最后放回夹子。
- **关键说明**：捏合夹柄，直到两侧夹口都压住面包表皮。搬运中保持夹紧，到托盘上方再松开。

---

<a id="beanbag_toss"></a>

### 双手沙包抛接 · Beanbag Toss (`beanbag_toss`)

[![双手沙包抛接](images/tasks/beanbag_toss.jpg)](images/tasks/beanbag_toss.jpg)

- **启动命令**：`revobench visualize --task beanbag_toss`
- **DTCH**：`D2-T3-C4-H2`
- [下载本任务完整录像 · 0:17.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/beanbag_toss.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Continuous Toss`、`Left → Right`、`Right → Left`、`Pick Up L`、`Pick Up R`
- **任务内容**：在机器人左右掌间单次抛接沙包、从桌面左右固定点拾起并翻腕托稳，或点击 **Continuous Toss** 从当前持包手（初次从右手）连续换手抛接 6 次。左右均以机器人自身为准。
- **关键说明**：五个按钮共用同一个 60 Hz 视触觉 DAgger 学生策略，输入仅为头部 256×192 RGB 图像、双手各 6 路法向载荷（五指与掌心，单位 N）及自身历史指令，不接收物体真值、实测关节角、按钮或示范视频。接触由 MuJoCo 以 480 Hz 求解、Isaac Sim 实时显示；连续点击时保留沙包状态与策略记忆，掉包后点 **Reset** 重置。

---

<a id="bun_weighing"></a>

### 夹馒头称重 · Bun Weighing (`bun_weighing`)

[![夹馒头称重](images/tasks/bun_weighing.jpg)](images/tasks/bun_weighing.jpg)

- **启动命令**：`revobench visualize --task bun_weighing`
- **DTCH**：`D3-T2-C1-H2`
- [下载本任务完整录像 · 1:09.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/bun_weighing.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Target (g)`（`12` / `24` / `36` / `50`）→ `Execute`、`Add One`、`Remove One`
- **任务内容**：选择 12、24、36 或 50 克。右手用弹簧夹把馒头放到秤上称量，完成后放回夹子。
- **关键说明**：**Execute** 开始新一轮称量。**Add One** 和 **Remove One** 在现有称量结果上增减一个馒头，其余馒头保持原位。

---

<a id="carry_dutch_oven"></a>

### 双手端铸铁锅 · Carry Dutch Oven (`carry_dutch_oven`)

[![双手端铸铁锅](images/tasks/carry_dutch_oven.jpg)](images/tasks/carry_dutch_oven.jpg)

- **启动命令**：`revobench visualize --task carry_dutch_oven`
- **DTCH**：`D2-T2-C3-H1`
- [下载本任务完整录像 · 0:18.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/carry_dutch_oven.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Carry Pot`
- **任务内容**：双手握住两侧锅耳，将锅提起至少 60 毫米，平移至目标位置后放下。
- **关键说明**：两手拇指从上方压住锅耳，食指和中指从下方托住。保持锅身平稳，待桌面承重后再松手。

---

<a id="chopsticks_transfer"></a>

### 用筷子夹起寿司并端碟接应 · Chopsticks and Saucer (`chopsticks_transfer`)

[![用筷子夹起寿司并端碟接应](images/tasks/chopsticks_transfer.jpg)](images/tasks/chopsticks_transfer.jpg)

- **启动命令**：`revobench visualize --task chopsticks_transfer`
- **DTCH**：`D3-T3-C4-H2`
- **Skills**：`Chopsticks and raised saucer`
- **任务内容** 拿起两根筷子夹起寿司，用另一只手端起小碟，在空中接住寿司，再把筷子放回筷架。
- **关键说明** 检查筷尖间距的变化。手指直接接触寿司会判失败。

---

<a id="coffee_handle_turn"></a>

### 拧咖啡机手柄 · Coffee Handle Turn (`coffee_handle_turn`)

[![拧咖啡机手柄](images/tasks/coffee_handle_turn.jpg)](images/tasks/coffee_handle_turn.jpg)

- **启动命令**：`revobench visualize --task coffee_handle_turn`
- **DTCH**：`D2-T2-C3-H2`
- [下载本任务完整录像 · 0:24.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/coffee_handle_turn.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Unlock & Relock`
- **任务内容**：右手把咖啡滤柄旋转约 50° 解锁，左手从下方托住双出液嘴。双手下移取出滤柄，再对准槽口向上装回，反向旋紧。
- **关键说明**：三个卡耳退出冲煮头后，滤柄可自由移动。双手撤离后，冲煮头须独立承重至少 1.5 秒。

---

<a id="coin_roll"></a>

### 指背翻币与双手抛接 · Coin Roll (`coin_roll`)

[![指背翻币与双手抛接](images/tasks/coin_roll.jpg)](images/tasks/coin_roll.jpg)

- **启动命令**：`revobench visualize --task coin_roll`
- **DTCH**：`D4-T3-C4-H2`
- [下载本任务完整录像 · 0:11.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/coin_roll.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Left Hand` / `Right Hand` + `Roll Left`、`Roll Right`、`Toss to L`、`Toss to R`
- **任务内容**：让硬币沿四指指背连续翻面三次，并直接抛给对侧手接稳与回抛。可直接点 **Toss to L** / **Toss to R**（字母指接币手）完成往返，也可先选 **Left Hand** / **Right Hand** 再点 **Roll Left** / **Roll Right** 自由组合，翻币途中可预约抛接。
- **关键说明**：在 Isaac Sim 5.1.0 PhysX（480 Hz 接触、60 Hz 固定起点离线开环规划，非 RL）中运行，查看器实时校验指背承托顺序、翻面、腾空与接稳，衔接动作沿用同一枚自由刚体硬币。食指抛出后支持回抛，小指抛出接稳即止；掉币后点 **Reset** 重试。

---

<a id="concert_cello"></a>

### 大提琴前奏曲 · Concert Cello (`concert_cello`)

[![大提琴前奏曲 · Concert Cello](images/tasks/concert_cello.jpg)](images/tasks/concert_cello.jpg)

- **启动命令**：`revobench visualize --task concert_cello`
- **DTCH**：`D3-T3-C4-H2`
- [下载本任务完整录像 · 0:18.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/concert_cello.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Bach · BWV 1007`
- **任务内容**：在被动 2-DoF 尾针支撑的 4/4 音乐会大提琴上演奏巴赫无伴奏第一大提琴组曲《前奏曲》（BWV 1007）经典主题：左手四指独立按弦定音，右手持完全自由的 6-DoF 琴弓完成拉弓与推弓运弓。
- **关键说明**：480 Hz CPU PhysX 实测弓压与弓速直接驱动音画同步音频合成（`concert_cello_audio.py`），RevoSim MT 实时显示左手按弦压痕与右手持弓触觉。

---

<a id="concert_harp"></a>

### 音乐会竖琴卡农 · Concert Harp (`concert_harp`)

[![音乐会竖琴卡农 · Concert Harp](images/tasks/concert_harp.jpg)](images/tasks/concert_harp.jpg)

- **启动命令**：`revobench visualize --task concert_harp`
- **DTCH**：`D3-T3-C2-H2`
- [下载本任务完整录像 · 0:17.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/concert_harp.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Play Canon in D`
- **任务内容**：在 32 弦被动弹性音乐会竖琴（64 个刚体弦段与 96 个被动关节）上双手演奏 42 音双声部《D 大调卡农》，拇/食/中/无名指自然呈弧形压弦离弦并收指入掌，小指全程避让。
- **关键说明**：实测 480 Hz 指腹压弦偏转与离弦回弹直接驱动音画同步音频（`concert_harp_audio.py`），零邻弦误触并配双手 RevoSim MT 实时触觉。

---

<a id="cube_reorient"></a>

### 单手魔方还原 · Cube · Single Hand (`cube_reorient`)

[![单手魔方还原](images/tasks/cube_reorient.jpg)](images/tasks/cube_reorient.jpg)

- **启动命令**：`revobench visualize --task cube_reorient`
- **DTCH**：`D4-T3-C1-H4`
- [下载本任务完整录像 · 0:11.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/cube_reorient.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve`
- **任务内容**：先按预设样例或随机 3/6 步打乱魔方，再由右手在掌中连续翻转魔方并逐层拧动还原，双臂伴随自然协同运动。
- **关键说明**：结合 Kociemba 求解器与内置 PyTorch 翻转策略（`teacher.pt`），可在右侧实时查看十指视触觉和双手压阻分布。内置策略可还原全部 7 个预设样例且魔方块间刚性穿透均在 0.5 mm 内，但手壳与魔方的穿透及手指自接触仍未通过完整接触验收（`tests/run_cube_contacts.py`）。该技能作为交互式 RL 演示基线提供，暂不计入通过严格接触验收的基线，且预设样例结果不代表随机打乱成功率。

---

<a id="daily_tabletop_deal_playing_cards"></a>

### 分发3张扑克牌 · Deal 3 playing cards (`daily_tabletop_deal_playing_cards`)

[![分发3张扑克牌](images/tasks/daily_tabletop_deal_playing_cards.jpg)](images/tasks/daily_tabletop_deal_playing_cards.jpg)

- **启动命令**：`revobench visualize --task daily_tabletop_deal_playing_cards`
- **DTCH**：`D1-T3-C1-H1`
- **Skills**：`Deal 3 playing cards`
- **任务内容** 从六张牌中逐张取出最上面的三张，放到桌上，余下三张留在牌托里。
- **关键说明** 按 6、5、4 的顺序发牌。最后一秒，六张牌都要保持静止，手不能碰牌。

---

<a id="daily_tabletop_scrub_cup_interior"></a>

### 刷杯子内侧 · Scrub Cup Interior (`daily_tabletop_scrub_cup_interior`)

[![刷杯子内侧](images/tasks/daily_tabletop_scrub_cup_interior.jpg)](images/tasks/daily_tabletop_scrub_cup_interior.jpg)

- **启动命令**：`revobench visualize --task daily_tabletop_scrub_cup_interior`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:24.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/daily_tabletop_scrub_cup_interior.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Scrub cup interior`
- **任务内容**：左手扶稳杯子，右手把刷子伸进杯内，沿内壁刷洗后抽出。
- **关键说明**：刷头须压住内壁，沿圆周刷过至少 270°，覆盖至少三个象限。

---

<a id="daily_tabletop_sweep_waste_into_dustpan"></a>

### 桌面扫垃圾入簸箕 · Sweep Waste Into Dustpan (`daily_tabletop_sweep_waste_into_dustpan`)

[![桌面扫垃圾入簸箕](images/tasks/daily_tabletop_sweep_waste_into_dustpan.jpg)](images/tasks/daily_tabletop_sweep_waste_into_dustpan.jpg)

- **启动命令**：`revobench visualize --task daily_tabletop_sweep_waste_into_dustpan`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:11.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/daily_tabletop_sweep_waste_into_dustpan.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Sweep into Pan`
- **任务内容**：左手将簸箕贴住桌面，右手挥刷一次，把三个纸团扫过簸箕前沿。
- **关键说明**：三个纸团都要由刷毛推入簸箕，刷子撤离后仍须全部留在里面。

---

<a id="daily_tabletop_unscrew_bottle_cap"></a>

### 双手拧开塑料瓶盖 · Unscrew Bottle Cap (`daily_tabletop_unscrew_bottle_cap`)

[![双手拧开塑料瓶盖](images/tasks/daily_tabletop_unscrew_bottle_cap.jpg)](images/tasks/daily_tabletop_unscrew_bottle_cap.jpg)

- **启动命令**：`revobench visualize --task daily_tabletop_unscrew_bottle_cap`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:18.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/daily_tabletop_unscrew_bottle_cap.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Unscrew bottle cap`
- **任务内容**：左手扶稳直立的 450 毫升 PET 瓶，右手拧动带防滑纹的瓶盖。三个卡耳沿螺旋斜面上升并脱开后，将盖子提起放在一旁。
- **关键说明**：瓶盖靠卡耳与斜面的接触随旋转上升。瓶身偏移须控制在 20 毫米内，触觉目标为 `Bottle + cap`。

---

<a id="desk_books"></a>

### 合书并整理书架 · Desk Books (`desk_books`)

[![合书并整理书架](images/tasks/desk_books.jpg)](images/tasks/desk_books.jpg)

- **启动命令**：`revobench visualize --task desk_books`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 0:43.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_books.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine`
- **任务内容**：右手扶住摊开的书，左手屈指勾起封面合书。随后双手依次把 Orbit、Atlas、Alpine 放到书架上。
- **关键说明**：双手平夹书的两侧，逐本平放叠好。每次松手后都检查新放的书和下层书是否仍有稳定支撑。

---

<a id="desk_cup"></a>

### 收纳茶具并挂杯 · Desk Cup (`desk_cup`)

[![收纳茶具并挂杯](images/tasks/desk_cup.jpg)](images/tasks/desk_cup.jpg)

- **启动命令**：`revobench visualize --task desk_cup`
- **DTCH**：`D2-T2-C1-H2`
- [下载本任务完整录像 · 0:41.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_cup.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Store Scoop` → `Remove Lid` → `Hang Cup`
- **任务内容**：右手先将勺子放入托盘，再取下杯盖放进另一格，随后提起杯子，边翻转边挂上杯架。
- **关键说明**：向上翻转杯子时，让挂枝伸到杯沿下方。待挂枝承重后再松手，勺子和杯盖应留在各自的托盘格内。

---

<a id="desk_drawer"></a>

### 开抽屉收纳文具 · Desk Drawer (`desk_drawer`)

[![开抽屉收纳文具](images/tasks/desk_drawer.jpg)](images/tasks/desk_drawer.jpg)

- **启动命令**：`revobench visualize --task desk_drawer`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 0:40.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_drawer.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer`
- **任务内容**：右手把纸团放入纸篓，再用食指勾住把手拉开抽屉。左手放入橡皮，右手放入小订书机，再用右手食指推回抽屉。
- **关键说明**：抽屉沿 180 毫米滑轨被动滑动。关好后须确认两件物品仍分别落在铺有毛毡的凹槽中。

---

<a id="desk_glasses"></a>

### 折眼镜并入盒 · Desk Glasses (`desk_glasses`)

[![折眼镜并入盒](images/tasks/desk_glasses.jpg)](images/tasks/desk_glasses.jpg)

- **启动命令**：`revobench visualize --task desk_glasses`
- **DTCH**：`D2-T2-C3-H2`
- [下载本任务完整录像 · 0:18.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_glasses.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Fold Temples` → `Store Glasses`
- **任务内容**：左手先折内侧镜腿，右手再折外侧镜腿，每次都由另一只手的拇指抵住镜框。右手单独提起折好的眼镜，放进眼镜盒。
- **关键说明**：右手拇指抵住镜框，食指、中指和无名指压住叠好的镜腿，待盒内衬托住眼镜后松手。

---

<a id="desk_organization"></a>

### 桌面整理并关灯 · Desk Organization (`desk_organization`)

[![桌面整理并关灯](images/tasks/desk_organization.jpg)](images/tasks/desk_organization.jpg)

- **启动命令**：`revobench visualize --task desk_organization`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 1:10.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_organization.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off`
- **任务内容**：分两次将桌面纸团丢入垃圾桶，手机归入充电座，耳机挂上支架，最后用左手食指按下弹簧开关关灯。
- **关键说明**：五步可组合 **Desk** 场景，包含真实的弹簧开关触发与灯光响应，支持 **Run All** / **Finish All** 及按步切换触觉目标。

---

<a id="desk_pens"></a>

### 盖笔帽并分类插笔 · Desk Pens (`desk_pens`)

[![盖笔帽并分类插笔](images/tasks/desk_pens.jpg)](images/tasks/desk_pens.jpg)

- **启动命令**：`revobench visualize --task desk_pens`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 1:22.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/desk_pens.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen`
- **任务内容**：左手拿住马克笔，右手将笔帽压到止口。把盖好的马克笔放入笔筒，再用右手依次将蓝色、琥珀色和绿色的笔插入对应孔位。
- **关键说明**：两指在偏离笔杆中心约 30 毫米处夹住散笔，让它靠重力转正。每次松手后复查先前放好的笔。

---

<a id="dj_turntable"></a>

### DJ 打碟 · DJ Turntable (`dj_turntable`)

[![DJ 打碟](images/tasks/dj_turntable.jpg)](images/tasks/dj_turntable.jpg)

- **启动命令**：`revobench visualize --task dj_turntable`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 0:13.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/dj_turntable.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`DJ Set`
- **任务内容**：每一拍，左手食指都靠摩擦带动唱盘正反转，右手食指则按 1、2、3、4、3、1、4、2 的顺序敲击四个弹簧鼓垫。
- **关键说明**：每拍都要检测到唱盘双向运动，指定鼓垫须压下超过 2 毫米。两次敲击之间让鼓垫回弹。

---

<a id="double_dice_reorient"></a>

### 双手骰子翻面 · Double Dice Reorient (`double_dice_reorient`)

[![双手骰子翻面](images/tasks/double_dice_reorient.jpg)](images/tasks/double_dice_reorient.jpg)

- **启动命令**：`revobench visualize --task double_dice_reorient`
- **DTCH**：`D4-T3-C2-H1`
- [下载本任务完整录像 · 0:03.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/double_dice_reorient.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Left`（`1`–`6`）、`Right`（`1`–`6`）→ `Turn`
- **任务内容**：每次 `Turn` 都独立从两颗骰子 1 点朝上的托握姿态开始。双手掌心朝上，手指在掌内主动滚动骰子，并根据朝向反馈持续纠偏。
- **关键说明**：左右目标点数共有 36 种组合。结束时，两颗骰子的目标面都须对准正上方，且每只手至少有两根手指保持与骰子接触。

---

<a id="drumkit"></a>

### 架子鼓摇滚律动 · Drumkit (`drumkit`)

[![架子鼓摇滚律动 · Drumkit](images/tasks/drumkit.jpg)](images/tasks/drumkit.jpg)

- **启动命令**：`revobench visualize --task drumkit`
- **DTCH**：`D2-T3-C2-H2`
- [下载本任务完整录像 · 0:16.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/drumkit.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Rock Groove`
- **任务内容**：双手以全包式对称握法（Matched Grip）持握两支自由 6-DoF 5A 鼓槌，在被动四件套架子鼓（军鼓、落地桶鼓、Crash 镲、Ride 镲）上完成 54 次击打的摇滚律动演奏。
- **关键说明**：480 Hz 实测槌头击打冲量与鼓面/吊镲被动位移驱动立体声打击乐音频（`drumkit_audio.py`），全程记录双手掌垫与多指 RevoSim MT 触觉。

---

<a id="fasten_screw"></a>

### 电动螺丝刀拧螺丝 · Fasten Screw (`fasten_screw`)

[![电动螺丝刀拧螺丝](images/tasks/fasten_screw.jpg)](images/tasks/fasten_screw.jpg)

- **启动命令**：`revobench visualize --task fasten_screw`
- **DTCH**：`D3-T3-C1-H2`
- [下载本任务完整录像 · 0:27.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/fasten_screw.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pick Up` → `Fasten` → `Dock`
- **任务内容**：右手从支架取下电动工具，将六角套筒套上螺钉头。拇指与中指、无名指和小指握住手柄，食指扣动扳机。
- **关键说明**：套筒须保持受力并随螺钉下降，每转前进 6 毫米。旋入至少 3.85 圈、行程达到 23–24.1 毫米后，松开扳机并将工具归架。

---

<a id="fold_phone"></a>

### 展开并重新折叠手机 · Unfold and Refold a Phone (`fold_phone`)

[![展开并重新折叠手机](images/tasks/fold_phone.jpg)](images/tasks/fold_phone.jpg)

- **启动命令**：`revobench visualize --task fold_phone`
- **DTCH**：`D2-T2-C3-H2`
- **Skills**：`Fold phone`
- **任务内容** 从闭合状态开始，双手展开手机，保持展开姿态抬起再放下，最后重新合上。
- **关键说明** 两根铰链都要转动。松手后手机要保持闭合，静置在桌面。

---

<a id="folder_store_pen"></a>

### 文件夹收笔 · Folder Store Pen (`folder_store_pen`)

[![文件夹收笔](images/tasks/folder_store_pen.jpg)](images/tasks/folder_store_pen.jpg)

- **启动命令**：`revobench visualize --task folder_store_pen`
- **DTCH**：`D1-T2-C2-H3`
- [下载本任务完整录像 · 0:44.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/folder_store_pen.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Lift Pen` → `Open` → `Store Pen` → `Close`
- **任务内容**：右手提起笔并保持悬空，左手食指翻开文件夹。右手将笔放入并撤离，再由左手合上封面。
- **关键说明**：封面翻开超过 100° 后再放笔。结束时封面与闭合位置的夹角须在 5° 以内，笔应留在夹内。

---

<a id="fridge_drinks"></a>

### 桌面冰箱取饮料 · Fridge Drinks (`fridge_drinks`)

[![桌面冰箱取饮料](images/tasks/fridge_drinks.jpg)](images/tasks/fridge_drinks.jpg)

- **启动命令**：`revobench visualize --task fridge_drinks`
- **DTCH**：`D2-T2-C2-H2`
- [下载本任务完整录像 · 0:30.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/fridge_drinks.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Open Door` → `Take Orange` → `Take Lime` → `Close Door`
- **任务内容**：右手抓住竖把手将桌面小冰箱门拉开约 80°，左手依次取出橙汁和青柠饮料直立放在桌上，最后右手推把手关紧冰箱门。
- **关键说明**：采用五次 B 样条平滑手臂过渡（放完橙汁后顺势伸向青柠瓶，减少无效收臂），全程 PhysX 真实接触驱动，校验悬空抓取、双瓶直立稳放及门轴被动闭合；触觉目标依次切换至门、橙汁、青柠瓶和门。

---

<a id="fruit_basket"></a>

### 双手装水果 · Fruit Basket (`fruit_basket`)

[![双手装水果](images/tasks/fruit_basket.jpg)](images/tasks/fruit_basket.jpg)

- **启动命令**：`revobench visualize --task fruit_basket`
- **DTCH**：`D1-T1-C2-H1`
- [下载本任务完整录像 · 0:13.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/fruit_basket.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Fill Basket`
- **任务内容**：左右手交替协同抓起五种水果（苹果、柠檬、青柠、橘子、梨）并依次放入藤篮，一只手运送时另一只手提前伸向下一颗。
- **关键说明**：固定布局下的 PhysX 技能，五颗水果与藤篮均为自由刚体；校验拇指与对侧指尖夹持越过篮沿，松手后藤篮直立且五颗水果全部停稳于篮沿以下，触觉面板按顺序跟踪当前水果。

---

<a id="hammer"></a>

### 锤子敲钉子 · Hammer (`hammer`)

[![锤子敲钉子](images/tasks/hammer.jpg)](images/tasks/hammer.jpg)

- **启动命令**：`revobench visualize --task hammer`
- **DTCH**：`D2-T2-C1-H1`
- [下载本任务完整录像 · 0:12.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/hammer.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pick Up Hammer` → `Drive Nail`
- **任务内容**：右手拿起锤子，转动手腕将锤面对准钉头，分两至四次敲入钉子。
- **关键说明**：每次敲击后都要抬锤。钉子累计下沉至少 50 毫米，每次下沉须对应一次撞击，两次敲击之间不得自行滑动。

---

<a id="hanzi_pen_writing"></a>

### 执笔书写“强脑科技” · Write Four Chinese Characters (`hanzi_pen_writing`)

[![执笔书写“强脑科技”](images/tasks/hanzi_pen_writing.jpg)](images/tasks/hanzi_pen_writing.jpg)

- **启动命令**：`revobench visualize --task hanzi_pen_writing`
- **DTCH**：`D2-T2-C1-H2`
- **Skills**：`Writing pen`
- **任务内容** 握笔依次书写“强脑科技”四个字，共 38 笔，换笔画时抬起笔尖。
- **关键说明** 逐笔检查笔尖受力和轨迹覆盖率，移笔时检查笔尖与纸面的距离。

---

<a id="insert_peg"></a>

### 方销插入 · Insert Peg (`insert_peg`)

[![方销插入](images/tasks/insert_peg.jpg)](images/tasks/insert_peg.jpg)

- **启动命令**：`revobench visualize --task insert_peg`
- **DTCH**：`D1-T2-C1-H1`
- [下载本任务完整录像 · 0:17.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/insert_peg.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Insert Peg`
- **任务内容**：左手抓住竖立的方销，旋转 90°，沿水平方向插入方孔。
- **关键说明**：将方销推到琥珀色标线越过夹具端面。松手撤离后，方销应稳定留在孔内。

---

<a id="insert_pen"></a>

### 插笔入筒 · Insert Pen (`insert_pen`)

[![插笔入筒](images/tasks/insert_pen.jpg)](images/tasks/insert_pen.jpg)

- **启动命令**：`revobench visualize --task insert_pen`
- **DTCH**：`D1-T1-C1-H1`
- [下载本任务完整录像 · 0:22.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/insert_pen.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Insert Pen`
- **任务内容**：左手拇指、食指和中指夹起平放的笔，转腕将笔竖起，笔帽朝下插进分格笔筒的空位。
- **关键说明**：不要碰乱相邻的三件文具。松手后，笔须在目标格中保持直立五秒。

---

<a id="insert_pipette"></a>

### 移液管插入容器 · Insert Pipette (`insert_pipette`)

[![移液管插入容器](images/tasks/insert_pipette.jpg)](images/tasks/insert_pipette.jpg)

- **启动命令**：`revobench visualize --task insert_pipette`
- **DTCH**：`D2-T2-C1-H1`
- [下载本任务完整录像 · 0:17.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/insert_pipette.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Insert Pipette`
- **任务内容**：左手三指从托盘支座上夹起移液管，将其转至竖直，再把管尖伸入烧瓶口。
- **关键说明**：管尖须在瓶口下方 40–60 毫米处保持两秒。三个指腹均须持续受力，移液管不得碰到玻璃。

---

<a id="install_dimm_power_on"></a>

### 安装内存条并开机 · Install DIMM Power On (`install_dimm_power_on`)

[![安装内存条并开机](images/tasks/install_dimm_power_on.jpg)](images/tasks/install_dimm_power_on.jpg)

- **启动命令**：`revobench visualize --task install_dimm_power_on`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 0:21.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/install_dimm_power_on.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Install DIMM` → `Power On`
- **任务内容**：查看器默认启动场景：双手取出内存条对准主板插槽压入坐稳，确认后由右手食指按下机箱电源键，点亮灯带并启动风扇。
- **关键说明**：两步 PhysX 技能，确认内存条安装到位后解锁 **Power On**，触觉目标自动从 `dimm` 切换为 `power_cap`。

---

<a id="kettle_pour"></a>

### 右手正握提壶倾倒 · Pour from a Kettle (`kettle_pour`)

[![右手正握提壶倾倒](images/tasks/kettle_pour.jpg)](images/tasks/kettle_pour.jpg)

- **启动命令**：`revobench visualize --task kettle_pour`
- **DTCH**：`D2-T3-C1-H2`
- **Skills**：`Kettle crossbar`
- **任务内容** 右手正握壶顶横梁，提壶后把壶嘴对准杯子倾倒，再把壶放回桌面。
- **关键说明** 壶内装有 36 颗模拟颗粒，至少 18 颗要经过壶嘴进入杯中。

---

<a id="kitchen"></a>

### 锅中取菜装碗 · Kitchen (`kitchen`)

[![锅中取菜装碗](images/tasks/kitchen.jpg)](images/tasks/kitchen.jpg)

- **启动命令**：`revobench visualize --task kitchen`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:46.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/kitchen.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Serve from Wok`
- **任务内容**：左手扶住炒锅，右手用锅铲分三次将五块食材盛进碗里。先铲土豆和胡萝卜，再铲香菇，最后铲牛肉和猪肉。
- **关键说明**：每块食材都须由铲面承托越过锅碗间隙，并在碗内停稳。炒锅位移须小于 5 毫米，最后放回锅铲并松开两侧手柄。

---

<a id="lift_basket"></a>

### 竖起双提手搬篮子 · Lift a Basket by Its Handles (`lift_basket`)

[![竖起双提手搬篮子](images/tasks/lift_basket.jpg)](images/tasks/lift_basket.jpg)

- **启动命令**：`revobench visualize --task lift_basket`
- **DTCH**：`D2-T2-C3-H2`
- **Skills**：`Raise the handles and move a basket`
- **任务内容** 先竖起两侧提手，再用双手各握一侧提手，将篮子提起并搬到目标位置。
- **关键说明** 篮子抬升到 6 厘米之前，两只提手须分别向相反方向转起。检查会分别统计两侧把手的受力。

---

<a id="lift_bucket"></a>

### 提水桶 · Lift Bucket (`lift_bucket`)

[![提水桶](images/tasks/lift_bucket.jpg)](images/tasks/lift_bucket.jpg)

- **启动命令**：`revobench visualize --task lift_bucket`
- **DTCH**：`D1-T2-C1-H2`
- [下载本任务完整录像 · 0:26.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/lift_bucket.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Carry Bucket`
- **任务内容**：右手掌心向上从下方勾起活动提梁。提梁立起时，握把沿食指滚动，随后提起水桶并搬至目标位置。
- **关键说明**：先立起提梁，再将桶身提离桌面至少 60 毫米。到达目标后先把桶放稳，再松开提梁。

---

<a id="lift_carton"></a>

### 双手搬纸箱 · Lift Carton (`lift_carton`)

[![双手搬纸箱](images/tasks/lift_carton.jpg)](images/tasks/lift_carton.jpg)

- **启动命令**：`revobench visualize --task lift_carton`
- **DTCH**：`D1-T3-C3-H1`
- [下载本任务完整录像 · 0:16.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/lift_carton.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Refresh Target`、`Move Carton`
- **任务内容**：双手合抱抬起纸箱并搬运至目标标记位放稳；搬运前可随时点 **Refresh Target** 刷新目标位置与朝向。
- **关键说明**：支持在可达工作空间内随机刷新目标位姿，全程 PhysX 接触校验双手合抱与落位稳定性。

---

<a id="lift_kettle_lid"></a>

### 提水壶盖 · Lift Kettle Lid (`lift_kettle_lid`)

[![提水壶盖](images/tasks/lift_kettle_lid.jpg)](images/tasks/lift_kettle_lid.jpg)

- **启动命令**：`revobench visualize --task lift_kettle_lid`
- **DTCH**：`D2-T2-C1-H2`
- [下载本任务完整录像 · 0:32.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/lift_kettle_lid.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Lift Lid` → `Lower Lid`
- **任务内容**：**Lift Lid** 用右手拇指、食指和中指握住壶盖旋钮，提起壶盖，正放在桌上并松手。**Lower Lid** 重新抓起壶盖放回壶口。
- **关键说明**：两次搬运之间须完全松手。放回时要把壶盖凸耳与壶口缺口对齐，松手后壶盖须平整贴合。

---

<a id="lift_pot_lid"></a>

### 提锅盖 · Lift Pot Lid (`lift_pot_lid`)

[![提锅盖](images/tasks/lift_pot_lid.jpg)](images/tasks/lift_pot_lid.jpg)

- **启动命令**：`revobench visualize --task lift_pot_lid`
- **DTCH**：`D2-T2-C1-H2`
- [下载本任务完整录像 · 0:27.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/lift_pot_lid.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Lift Lid` → `Lower Lid`
- **任务内容**：`Lift Lid` 用右手三指提起锅盖，放到桌面后松手。`Lower Lid` 从桌面重新抓住提手，将锅盖水平放回锅沿。
- **关键说明**：锅盖可自由移动。每一步都须在手完全离开后，确认锅盖在指定承托面上水平停稳。锅身须全程保持原位。

---

<a id="make_burger"></a>

### 制作汉堡 · Make Burger (`make_burger`)

[![制作汉堡](images/tasks/make_burger.jpg)](images/tasks/make_burger.jpg)

- **启动命令**：`revobench visualize --task make_burger`
- **DTCH**：`D1-T1-C2-H2`
- [下载本任务完整录像 · 0:20.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/make_burger.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Run All` / `Finish All` 或 `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top`
- **任务内容**：从底层面包开始，依次放上肉饼、奶酪、番茄、生菜和顶层面包。
- **关键说明**：**Run All** 可一次叠完整个汉堡，也可逐层操作。中途点击 **Finish All** 会保留已叠好的部分并继续。

---

<a id="open_book"></a>

### 书架取书并摊开 · Open Book (`open_book`)

[![书架取书并摊开](images/tasks/open_book.jpg)](images/tasks/open_book.jpg)

- **启动命令**：`revobench visualize --task open_book`
- **DTCH**：`D1-T2-C3-H2`
- [下载本任务完整录像 · 0:21.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/open_book.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Take Book` → `Set Down` → `Open`
- **任务内容**：双手从书架取出合上的书，平放在桌上。左手扶稳书身，右手屈指勾起封面并翻开。
- **关键说明**：取书和放书时保持书本合拢。放到阅读位置后再翻开，直到两边都平放在桌面上。

---

<a id="open_fridge"></a>

### 落地冰箱开门 · Open Fridge (`open_fridge`)

[![落地冰箱开门](images/tasks/open_fridge.jpg)](images/tasks/open_fridge.jpg)

- **启动命令**：`revobench visualize --task open_fridge`
- **DTCH**：`D2-T2-C1-H1`
- [下载本任务完整录像 · 0:08.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/open_fridge.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Open Fridge`
- **任务内容**：机器人正面面向落地双门冰箱，右手手指勾住竖把手后方，沿圆弧将上层冷藏门拉开约 60° 后松手，下层冷冻门保持关闭。
- **关键说明**：带被动阻尼铰链的 PhysX 接触技能；执行期间校验多指与把手接触，撤臂后门须停稳在至少 50° 开度，点 **Reset** 恢复关门状态。

---

<a id="open_laptop"></a>

### 打开笔记本电脑 · Open a Laptop (`open_laptop`)

[![打开笔记本电脑](images/tasks/open_laptop.jpg)](images/tasks/open_laptop.jpg)

- **启动命令**：`revobench visualize --task open_laptop`
- **DTCH**：`D1-T2-C1-H1`
- **Skills**：`Laptop lid and base`
- **任务内容** 从屏幕前沿抬起上盖，沿原有铰链打开笔记本电脑。
- **关键说明** 撤手后继续检查开度和铰链角度变化，确认屏幕能保持打开。

---

<a id="open_stapler"></a>

### 开合订书机 · Open Stapler (`open_stapler`)

[![开合订书机](images/tasks/open_stapler.jpg)](images/tasks/open_stapler.jpg)

- **启动命令**：`revobench visualize --task open_stapler`
- **DTCH**：`D2-T2-C3-H2`
- [下载本任务完整录像 · 0:27.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/open_stapler.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Open` → `Load Strip` → `Close`
- **任务内容**：左手扶住底座，右手翻开上盖。上盖自行保持开启后，右手把整条订书钉装入钉槽，再由左手合盖。
- **关键说明**：松手后上盖须保持至少 95° 的开度。合盖后与闭合位置的夹角须在 1° 以内，双手撤离后钉条仍须平放在槽底。

---

<a id="operate_scissors"></a>

### 单手开合剪刀 · Open and Close Scissors (`operate_scissors`)

[![单手开合剪刀](images/tasks/operate_scissors.jpg)](images/tasks/operate_scissors.jpg)

- **启动命令**：`revobench visualize --task operate_scissors`
- **DTCH**：`D3-T2-C1-H1`
- **Skills**：`Scissor handles`
- **任务内容** 右手拇指和中指分别驱动两侧手柄，张开剪刀后再合拢，松手让剪刀留在桌上。
- **关键说明** 开度至少达到铰链行程的 75%，再合至 10% 以内。左手接触剪刀会判失败。

---

<a id="pen_spin"></a>

### 单手转笔 · Pen Spin (`pen_spin`)

[![单手转笔](images/tasks/pen_spin.jpg)](images/tasks/pen_spin.jpg)

- **启动命令**：`revobench visualize --task pen_spin`
- **DTCH**：`D4-T3-C1-H1`
- [下载本任务完整录像 · 0:07.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/pen_spin.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Grasp & Start`、`Forward`、`Reverse`、`Stop`
- **任务内容**：右手抓起笔并开始连续掌中转笔，运行中可随时点击 **Forward**、**Reverse** 或 **Stop** 切换旋转方向或制动停稳。
- **关键说明**：由内置 ONNX 强化学习策略（`policy_v40.onnx`）实时驱动，支持在右侧同步查看指尖与掌面触觉反馈。

---

<a id="plug_charger"></a>

### 插充电插头 · Plug Charger (`plug_charger`)

[![插充电插头](images/tasks/plug_charger.jpg)](images/tasks/plug_charger.jpg)

- **启动命令**：`revobench visualize --task plug_charger`
- **DTCH**：`D1-T2-C1-H1`
- [下载本任务完整录像 · 0:20.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/plug_charger.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Plug In`
- **任务内容**：左手抓起充电器，将两片扁插脚分别对准插孔，沿插孔方向推入后松手。
- **关键说明**：两片插脚都须位于各自的槽内。松手后，插入较浅的那片尖端仍应深入插座 15.5–17 毫米。

---

<a id="power_drill"></a>

### 电钻对准作业 · Power Drill (`power_drill`)

[![电钻对准作业](images/tasks/power_drill.jpg)](images/tasks/power_drill.jpg)

- **启动命令**：`revobench visualize --task power_drill`
- **DTCH**：`D2-T2-C1-H2`
- [下载本任务完整录像 · 0:28.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/power_drill.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pick Up Drill` → `Align` → `Put Back`
- **任务内容**：左手拿起电钻，将钻头转向下方，对准木板上的十字标记。随后让电钻以电池底座直立在桌面上，再松手。
- **关键说明**：钻尖须保持在板面上方 55 毫米的量规高度。动作只要求悬空对准，全程不接触木板或钻孔。

---

<a id="proposal_02_spoon_ball"></a>

### 从碗中舀球入盘 · Scoop a Golf Ball from a Bowl (`proposal_02_spoon_ball`)

[![从碗中舀球入盘](images/tasks/proposal_02_spoon_ball.jpg)](images/tasks/proposal_02_spoon_ball.jpg)

- **启动命令**：`revobench visualize --task proposal_02_spoon_ball`
- **DTCH**：`D2-T2-C1-H1`
- **Skills**：`Spoon, bowl and ball`
- **任务内容** 拿起勺子，从碗里舀出高尔夫球，送到盘中。
- **关键说明** 球从碗内起步。送球时要用勺子一直托住球，手不能碰球。

---

<a id="proposal_03_pliers_nut"></a>

### 用钳子夹螺母入盒 · Move a Nut with Pliers (`proposal_03_pliers_nut`)

[![用钳子夹螺母入盒](images/tasks/proposal_03_pliers_nut.jpg)](images/tasks/proposal_03_pliers_nut.jpg)

- **启动命令**：`revobench visualize --task proposal_03_pliers_nut`
- **DTCH**：`D3-T3-C1-H1`
- **Skills**：`Pliers and nut`
- **任务内容** 捏合钳柄夹住螺母，提离桌面，移到木盒上方再松开。
- **关键说明** 搬运中两侧钳口都要接触并支撑螺母，释放后螺母要留在盒内停稳。

---

<a id="proposal_05_erase_board"></a>

### 擦黑板 · Erase Board (`proposal_05_erase_board`)

[![擦黑板](images/tasks/proposal_05_erase_board.jpg)](images/tasks/proposal_05_erase_board.jpg)

- **启动命令**：`revobench visualize --task proposal_05_erase_board`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:28.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_05_erase_board.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Erase board`
- **任务内容**：左手扶住黑板框，右手拿起板擦，擦去标题下方的粉笔字，再把板擦放回桌面。
- **关键说明**：只有受压且滑动的毛毡接触区会擦除字迹。毛毡与板面的夹角须在 15° 以内，擦过至少 90% 的目标区域，同时保留标题。

---

<a id="proposal_07_turn_bread"></a>

### 叉铲翻面包 · Turn Bread (`proposal_07_turn_bread`)

[![叉铲翻面包](images/tasks/proposal_07_turn_bread.jpg)](images/tasks/proposal_07_turn_bread.jpg)

- **启动命令**：`revobench visualize --task proposal_07_turn_bread`
- **DTCH**：`D2-T3-C4-H2`
- [下载本任务完整录像 · 0:34.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_07_turn_bread.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Turn bread`
- **任务内容**：左手用叉子抵住面包边，右手将锅铲滑到吐司下方。双手配合翻转 180°，将吐司放回盘子中央，再放下两件餐具。
- **关键说明**：翻面时叉子和锅铲须配合承托，盘面也可以分担载荷。双手不得直接接触吐司。

---

<a id="proposal_100_balanced_tray_exchange"></a>

### 托稳托盘并交换两罐的位置 · Exchange Loads on a Tray (`proposal_100_balanced_tray_exchange`)

[![托稳托盘并交换两罐的位置](images/tasks/proposal_100_balanced_tray_exchange.jpg)](images/tasks/proposal_100_balanced_tray_exchange.jpg)

- **启动命令**：`revobench visualize --task proposal_100_balanced_tray_exchange`
- **DTCH**：`D2-T3-C4-H3`
- **Skills**：`Tray exchange`
- **任务内容** 一只手托住离桌的托盘，另一只手先移开一罐，再把两罐的位置对调。
- **关键说明** 检查托盘倾角，并跟踪暂未抓取的罐子是否滑动。

---

<a id="proposal_15_remote_regrasp"></a>

### 单手调整遥控器朝向 · Reorient a Remote in Hand (`proposal_15_remote_regrasp`)

[![单手调整遥控器朝向](images/tasks/proposal_15_remote_regrasp.jpg)](images/tasks/proposal_15_remote_regrasp.jpg)

- **启动命令**：`revobench visualize --task proposal_15_remote_regrasp`
- **DTCH**：`D4-T3-C1-H1`
- **Skills**：`Remote in hand`
- **任务内容** 右手拿起遥控器，在掌中换指转向，让发射端指向音箱。
- **关键说明** 按键面朝上。换向时不能借助桌面、音箱或左手。

---

<a id="proposal_16_extract_brushpen"></a>

### 抽出书下毛笔 · Extract Brushpen (`proposal_16_extract_brushpen`)

[![抽出书下毛笔](images/tasks/proposal_16_extract_brushpen.jpg)](images/tasks/proposal_16_extract_brushpen.jpg)

- **启动命令**：`revobench visualize --task proposal_16_extract_brushpen`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:11.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_16_extract_brushpen.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Extract brushpen`
- **任务内容**：左手轻压稳住压在竹节毛笔杆上的精装书，右手正手握住外露笔杆沿轴平稳抽出，抬离后轻放于书旁桌面并撤回双手。
- **关键说明**：在原生 PhysX（480 Hz）中校验真实书压初态、笔锋零触碰、书本水平位移 ≤20 mm 与抬高 ≤30 mm、终态书笔分离 ≥20 mm、正手姿态以及双手同步 RevoSim MT 触觉（`Book + brushpen`）。

---

<a id="proposal_21_separate_nested_cups"></a>

### 双手分离嵌套杯 · Separate Nested Cups (`proposal_21_separate_nested_cups`)

[![双手分离嵌套杯](images/tasks/proposal_21_separate_nested_cups.jpg)](images/tasks/proposal_21_separate_nested_cups.jpg)

- **启动命令**：`revobench visualize --task proposal_21_separate_nested_cups`
- **DTCH**：`D2-T3-C3-H1`
- **Skills**：`Separate nested cups`
- **任务内容** 一手按稳外杯，另一手捏住内杯向上拔出，再把两只杯子并排放好。
- **关键说明** 外杯抬升和水平位移均不得超过 2 厘米。两杯最终都要开口朝上并停稳。

---

<a id="proposal_24_pack_tetris"></a>

### 异形拼块入框 · Pack Tetris (`proposal_24_pack_tetris`)

[![异形拼块入框](images/tasks/proposal_24_pack_tetris.jpg)](images/tasks/proposal_24_pack_tetris.jpg)

- **启动命令**：`revobench visualize --task proposal_24_pack_tetris`
- **DTCH**：`D2-T2-C2-H2`
- [下载本任务完整录像 · 0:34.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_24_pack_tetris.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pack pieces`
- **任务内容**：左右手分工正手俯握 Z、T、L、I 四块带倒角实木拼块，依次抬离桌面、空中旋正并装入胡桃木拼图框的对应轮廓格位，撤臂后稳停。
- **关键说明**：在原生 PhysX（480 Hz）中运行的无把手侧壁抓放技能；校验每块真实抬离与空中转向、终态误差 ≤3 mm / ≤5°、块间零碰撞且稳停 2 秒，以及操作手五指 RevoSim MT 触觉（`T + I  /  Z + L`）。

---

<a id="proposal_27_reindex_tubes"></a>

### 试管架换位 · Reindex Tubes (`proposal_27_reindex_tubes`)

[![试管架换位](images/tasks/proposal_27_reindex_tubes.jpg)](images/tasks/proposal_27_reindex_tubes.jpg)

- **启动命令**：`revobench visualize --task proposal_27_reindex_tubes`
- **DTCH**：`D1-T2-C1-H3`
- [下载本任务完整录像 · 0:27.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_27_reindex_tubes.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Swap tubes`
- **任务内容**：借助胡桃木试管架上的第 4 个空孔，右手分三步完成 1 号红管与 3 号蓝管的纯竖直拔出、高位横移与插回交换，2 号黄管保持不动。
- **关键说明**：在原生 PhysX（480 Hz）中运行的受限孔位插拔技能（上部握区与下部滑插段差异化摩擦）；校验拔出前无提前横移、高位越管净空、架子与见证管极微漂移、倾角 ≤10° 及三指 RevoSim MT 触觉（`Sample tubes`）。

---

<a id="proposal_28_extract_l_piece"></a>

### L 块过窄缝 · Extract L Piece (`proposal_28_extract_l_piece`)

[![L 块过窄缝](images/tasks/proposal_28_extract_l_piece.jpg)](images/tasks/proposal_28_extract_l_piece.jpg)

- **启动命令**：`revobench visualize --task proposal_28_extract_l_piece`
- **DTCH**：`D2-T1-C1-H1`
- [下载本任务完整录像 · 0:16.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_28_extract_l_piece.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Turn through gap`
- **任务内容**：右手正手俯握实木 L 形拼块，在低位将长臂送入精装书与茶叶盒构成的窄通道，在喉部平滑转动让短臂尾脚依次通过，出缝后回正放入目标区。
- **关键说明**：在原生 PhysX（480 Hz）中以真实扫描书与茶叶盒构建窄缝；校验真实净宽阻止直推、低位防越顶（≤30 mm 且低于书顶）、缝内转向 >30°、零碰障碍且障碍位移 ≤10 mm，以及五指 RevoSim MT 触觉（`L piece`）。

---

<a id="proposal_31_bottom_book"></a>

### 抽底书稳闹钟 · Extract Bottom Book (`proposal_31_bottom_book`)

[![抽底书稳闹钟](images/tasks/proposal_31_bottom_book.jpg)](images/tasks/proposal_31_bottom_book.jpg)

- **启动命令**：`revobench visualize --task proposal_31_bottom_book`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:15.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_31_bottom_book.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Unload and pull`
- **任务内容**：左手稳夹载有自由木框闹钟的硬皮笔记本长边并小幅抬离卸荷，右手压住底书外露封面平稳沿桌面抽出，随后左手将笔记本连同闹钟轻放回桌面并撤回双手。
- **关键说明**：在原生 PhysX（480 Hz）中构建真实三层自由刚体堆叠；校验全程机器人零触碰闹钟、闹钟相对位移 ≤20 mm 与倾角 ≤15°、底书完全抽离且末 2 秒无手稳停，以及双手四指同步 RevoSim MT 触觉（`Notebook + book`）。

---

<a id="proposal_33_battery_gap"></a>

### 从狭缝中取出电池 · Retrieve a Battery from a Gap (`proposal_33_battery_gap`)

[![从狭缝中取出电池](images/tasks/proposal_33_battery_gap.jpg)](images/tasks/proposal_33_battery_gap.jpg)

- **启动命令**：`revobench visualize --task proposal_33_battery_gap`
- **DTCH**：`D1-T2-C1-H1`
- **Skills**：`Battery in the gap`
- **任务内容** 用指腹把电池从两罐之间引出，对捏提起并放到目标点。
- **关键说明** 两罐各自的位移不得超过 1 厘米，电池落点与目标点的距离也不得超过 1 厘米。

---

<a id="proposal_38_two_bottles_one_grasp"></a>

### 单手一次抓双瓶 · Two Bottles One Grasp (`proposal_38_two_bottles_one_grasp`)

[![单手一次抓双瓶](images/tasks/proposal_38_two_bottles_one_grasp.jpg)](images/tasks/proposal_38_two_bottles_one_grasp.jpg)

- **启动命令**：`revobench visualize --task proposal_38_two_bottles_one_grasp`
- **DTCH**：`D3-T2-C1-H1`
- [下载本任务完整录像 · 0:15.2](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_38_two_bottles_one_grasp.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Move both bottles`
- **任务内容**：仅用右手从上方一次包夹香水瓶与保湿油瓶，保持双瓶直立共同抬高并跨桌平移至红色凹底餐盘内轻放稳立，左手全程保持静止零接触。
- **关键说明**：在原生 PhysX（480 Hz）中以真实扫描瓶件与凹盘运行单手双物抓放；校验全程双瓶压缩接触与对侧夹持力、共同抬升 ≥30 mm 与平移 ≥200 mm、末 2 秒各自独立盘底支撑、自然正手姿态及右手三指 RevoSim MT 触觉（`Perfume + oil`）。

---

<a id="proposal_39_handoff_dumbbell"></a>

### 空中交接哑铃 · Dumbbell Handover (`proposal_39_handoff_dumbbell`)

[![空中交接哑铃](images/tasks/proposal_39_handoff_dumbbell.jpg)](images/tasks/proposal_39_handoff_dumbbell.jpg)

- **启动命令**：`revobench visualize --task proposal_39_handoff_dumbbell`
- **DTCH**：`D2-T3-C3-H2`
- **Skills**：`Hand over a dumbbell`
- **任务内容** 右手提起哑铃，在空中交给左手，左手将哑铃水平放到垫子上。
- **关键说明** 交接时哑铃离桌至少 5 厘米，右手松开后下落不得超过 1 厘米。

---

<a id="proposal_40_hat_brim"></a>

### 棒球帽空中换握 · Hat Brim Handover (`proposal_40_hat_brim`)

[![棒球帽空中换握](images/tasks/proposal_40_hat_brim.jpg)](images/tasks/proposal_40_hat_brim.jpg)

- **启动命令**：`revobench visualize --task proposal_40_hat_brim`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:14.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_40_hat_brim.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Regrip and turn`
- **任务内容**：左手捏住帽檐提起帽子，右手包住帽冠，在空中接过帽子，再把帽子翻正放在笔记本旁。
- **关键说明**：双手同时承托帽子的时间须达到 0.2 秒。交接后由右手单独完成翻转，帽子不得碰到笔记本。

---

<a id="proposal_43_roll_and_catch"></a>

### 桌面滚球接球 · Roll and Catch (`proposal_43_roll_and_catch`)

[![桌面滚球接球](images/tasks/proposal_43_roll_and_catch.jpg)](images/tasks/proposal_43_roll_and_catch.jpg)

- **启动命令**：`revobench visualize --task proposal_43_roll_and_catch`
- **DTCH**：`D2-T2-C3-H2`
- [下载本任务完整录像 · 0:18.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_43_roll_and_catch.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Roll and catch`
- **任务内容**：右手轻推棒球，让球沿桌面从纸巾盒旁滚过。左手张掌截停棒球，待球停稳后抓起，再轻放回桌面。
- **关键说明**：棒球离开右手后、接触左手前须自由滚动至少 150 mm，越过接球区边界的距离须 ≤50 mm。原生 PhysX（480 Hz）还会校验滚动打滑量、抓起前是否停稳，以及是否碰到纸巾盒。双手 RevoSim MT 目标为 `Baseball`。

---

<a id="proposal_50_stamp_notebook"></a>

### 笔记本定点盖印 · Stamp Notebook (`proposal_50_stamp_notebook`)

[![笔记本定点盖印](images/tasks/proposal_50_stamp_notebook.jpg)](images/tasks/proposal_50_stamp_notebook.jpg)

- **启动命令**：`revobench visualize --task proposal_50_stamp_notebook`
- **DTCH**：`D2-T2-C1-H2`
- [下载本任务完整录像 · 0:19.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_50_stamp_notebook.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Stamp notebook`
- **任务内容**：右手将印章依次对准摊开的笔记本内页上的两个方框，平压盖印。两次盖印之间将印章完全提起，最后把印章直立放回桌上。
- **关键说明**：印面与纸张受力接触后留下有方向的印迹。每次压印保持 0.3–0.8 秒，印面滑移须在 2 毫米以内。

---

<a id="proposal_52_two_tools_apple"></a>

### 铲勺协作托苹果 · Two Tools Apple (`proposal_52_two_tools_apple`)

[![铲勺协作托苹果](images/tasks/proposal_52_two_tools_apple.jpg)](images/tasks/proposal_52_two_tools_apple.jpg)

- **启动命令**：`revobench visualize --task proposal_52_two_tools_apple`
- **DTCH**：`D2-T3-C4-H2`
- [下载本任务完整录像 · 0:26.5](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_52_two_tools_apple.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Transfer apple`
- **任务内容**：左手握汤勺、右手握锅铲，以铲面从下斜托、勺兜从侧挡护真实红苹果，共同抬高 ≥30 mm 并水平转移 ≥150 mm 送入红色凹盘内，随后撤出两件工具放回桌面。
- **关键说明**：在原生 PhysX（480 Hz）中以真实扫描苹果与凹盘运行双厨具协作搬运；校验运输全程双工具共同承托、机器人零直接触碰苹果、盘内独立稳停 2 秒、自然正手姿态及双手同步 RevoSim MT 触觉（`Spoon + spatula`）。

---

<a id="proposal_55_roller_sponge"></a>

### 擀面杖滚压海绵 · Roller Sponge (`proposal_55_roller_sponge`)

[![擀面杖滚压海绵](images/tasks/proposal_55_roller_sponge.jpg)](images/tasks/proposal_55_roller_sponge.jpg)

- **启动命令**：`revobench visualize --task proposal_55_roller_sponge`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:20.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_55_roller_sponge.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Roll over sponge`
- **任务内容**：双手握住擀面杖两端，在海绵上向前滚压，再反向滚回。抬起擀面杖并放回桌面。
- **关键说明**：海绵表面随下方 23 条独立弹性支条压缩和回弹。前进和返回时都须带载滚过至少 80% 的行程。

---

<a id="proposal_58_wipe_plate_faces"></a>

### 持盘擦拭正反面 · Wipe Plate Faces (`proposal_58_wipe_plate_faces`)

[![持盘擦拭正反面](images/tasks/proposal_58_wipe_plate_faces.jpg)](images/tasks/proposal_58_wipe_plate_faces.jpg)

- **启动命令**：`revobench visualize --task proposal_58_wipe_plate_faces`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:39.2](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_58_wipe_plate_faces.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Wipe both faces`
- **任务内容**：左手直接无把手捏持真实陶瓷餐盘盘沿抬离桌面，右手持真实海绵先往返擦拭盘内面三个接触区，随后左手在空中平稳翻盘露底、右手擦拭外底面三个接触区，最终双物正放回桌稳停。
- **关键说明**：在原生 PhysX（480 Hz）中实现零假把手的真实盘沿抓握与空中翻盘擦拭；校验全程离桌五指持续支撑、零撞桌、正反面 6/6 分区带载擦拭行程、终态正放稳停 2 秒及双手同步 RevoSim MT 触觉（`Plate and sponge`）。

---

<a id="proposal_63_ball_plate_level"></a>

### 水平端盘运球 · Ball Plate Level (`proposal_63_ball_plate_level`)

[![水平端盘运球](images/tasks/proposal_63_ball_plate_level.jpg)](images/tasks/proposal_63_ball_plate_level.jpg)

- **启动命令**：`revobench visualize --task proposal_63_ball_plate_level`
- **DTCH**：`D2-T3-C4-H1`
- [下载本任务完整录像 · 0:18.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_63_ball_plate_level.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Carry the plate`
- **任务内容**：双手分别抓住陶瓷餐盘两侧的盘沿，水平端起餐盘，搬到杯垫旁放下。盘中的高尔夫球可自由滚动，双手不得碰球。
- **关键说明**：餐盘须在离桌高度 ≥40 mm 的条件下水平搬运至少 200 mm。球心相对盘心的水平偏移不得超过餐盘有效半径的 50%。原生 PhysX（480 Hz）还会校验落盘后是否稳停 2 秒。双手 RevoSim MT 目标为 `Plate rim`。

---

<a id="proposal_65_book_ramp_ball"></a>

### 搭书本斜坡滚球 · Book Ramp Ball (`proposal_65_book_ramp_ball`)

[![搭书本斜坡滚球](images/tasks/proposal_65_book_ramp_ball.jpg)](images/tasks/proposal_65_book_ramp_ball.jpg)

- **启动命令**：`revobench visualize --task proposal_65_book_ramp_ball`
- **DTCH**：`D2-T2-C2-H2`
- [下载本任务完整录像 · 0:20.9](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_65_book_ramp_ball.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Build ramp and roll`
- **任务内容**：左手拿起真实硬皮书将一侧搭靠在汤罐顶部形成面向托盘的自支撑斜坡，随后右手将自由高尔夫球轻放于斜坡高端并松手，让球仅靠重力滚下书本斜坡稳落托盘内。
- **关键说明**：在原生 PhysX（480 Hz）中基于四件真实扫描物实现自主搭坡与重力滚球；校验斜坡撤手自支撑、球在无外力接触下纯重力滚落入盘、终态静置 2 秒、自然手姿及双手 RevoSim MT 触觉（`Book + golf ball`）。

---

<a id="proposal_68_invert_bowl_plate"></a>

### 用盘盖碗并翻转 · Invert a Covered Bowl (`proposal_68_invert_bowl_plate`)

[![用盘盖碗并翻转](images/tasks/proposal_68_invert_bowl_plate.jpg)](images/tasks/proposal_68_invert_bowl_plate.jpg)

- **启动命令**：`revobench visualize --task proposal_68_invert_bowl_plate`
- **DTCH**：`D2-T3-C4-H2`
- **Skills**：`Bowl and cover plate`
- **任务内容** 用盘子盖住碗，双手夹紧盘和碗一起翻转，再拿开碗，露出盘中的球。
- **关键说明** 翻转期间球不能从盘碗之间掉出，移开碗后球要在盘中停稳。

---

<a id="proposal_71_meter_dice_cup"></a>

### 单手量杯逐颗倒骰子 · Meter Dice Cup (`proposal_71_meter_dice_cup`)

[![单手量杯逐颗倒骰子](images/tasks/proposal_71_meter_dice_cup.jpg)](images/tasks/proposal_71_meter_dice_cup.jpg)

- **启动命令**：`revobench visualize --task proposal_71_meter_dice_cup`
- **DTCH**：`D2-T3-C2-H2`
- [下载本任务完整录像 · 0:43.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_71_meter_dice_cup.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pour one at a time`
- **任务内容**：右手将三颗真实骰子逐一装入桌面空心蓝色量杯，随后左手握持杯壁抬至红色餐盘上方，通过三次受控倾倒与腕部回正停顿逐颗倒出三颗骰子，最终将空杯直立放回桌面。
- **关键说明**：在原生 PhysX（480 Hz）中以真实空心杯扫描体校验逐颗装杯、每次仅单颗出杯且间隔 ≥0.3 s、出杯间伴随杯体与手腕同步回正停顿、手指零伸入杯腔、终态静置 2 秒及 RevoSim MT 触觉（`Cup + dice`）。

---

<a id="proposal_72_cup_to_cup_ball"></a>

### 双手双杯倒球 · Cup to Cup Ball (`proposal_72_cup_to_cup_ball`)

[![双手双杯倒球](images/tasks/proposal_72_cup_to_cup_ball.jpg)](images/tasks/proposal_72_cup_to_cup_ball.jpg)

- **启动命令**：`revobench visualize --task proposal_72_cup_to_cup_ball`
- **DTCH**：`D2-T2-C3-H2`
- [下载本任务完整录像 · 0:19.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_72_cup_to_cup_ball.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pour golf ball`
- **任务内容**：左手直接环抱装有自由高尔夫球的蓝杯外壁、右手环抱空橙杯外壁，双杯同时抬离桌面并拉近杯沿，倾斜蓝杯将球平稳倒入橙杯后双杯回正直立放回桌面。
- **关键说明**：在原生 PhysX（480 Hz）中实现零假把手的双杯空中倒球；校验球零碰手/零碰桌且两杯零碰撞、接收时实扫杯沿间距 <30 mm、球经蓝杯内壁真实滚动出杯并稳落橙杯底部静置 2 秒，以及双手同步 RevoSim MT 触觉（`Blue + orange cups`）。

---

<a id="proposal_75_can_pyramid"></a>

### 横放罐头金字塔 · Can Pyramid (`proposal_75_can_pyramid`)

[![横放罐头金字塔](images/tasks/proposal_75_can_pyramid.jpg)](images/tasks/proposal_75_can_pyramid.jpg)

- **启动命令**：`revobench visualize --task proposal_75_can_pyramid`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 0:25.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_75_can_pyramid.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Stack cans`
- **任务内容**：先将两只真实扫描汤罐水平并排摆放在平坦桌面作为底座，再将第三只横放罐头平稳放进两只底罐之间的马鞍槽位，搭成自支撑的 2+1 金字塔。
- **关键说明**：在原生 PhysX（480 Hz）平坦桌面零挡块条件下校验上罐同时由两只底罐正向承托、上罐零触桌、轴线夹角均 <10°、双手撤离后自由静置 **3.0 秒**及 RevoSim MT 触觉（`Soup cans`）。

---

<a id="proposal_76_utensil_safe_handover"></a>

### 餐刀手柄安全交接 · Utensil Safe Handover (`proposal_76_utensil_safe_handover`)

[![餐刀手柄安全交接](images/tasks/proposal_76_utensil_safe_handover.jpg)](images/tasks/proposal_76_utensil_safe_handover.jpg)

- **启动命令**：`revobench visualize --task proposal_76_utensil_safe_handover`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:18.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_76_utensil_safe_handover.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Hand over knife safely`
- **任务内容**：右手严格抓持红木餐刀手柄抬起并递向左手；左手先在手柄另一段建立稳固对握承力后右手再松开，随后左手将餐刀稳妥放进真实扫描托盘内（刀尖朝向盘内）并撤臂稳停。
- **关键说明**：在原生 PhysX（480 Hz）中校验全 66 链路零触碰刀刃与刀尖、空中双手手柄连续共持约 0.95 s、刀尖朝内稳放盘底静置 2 秒、自然正手姿态及双手同步 RevoSim MT 触觉（`Knife handle`）。

---

<a id="proposal_88_edge_plate_retrieve"></a>

### 从桌边捏起餐盘 · Retrieve a Plate at the Table Edge (`proposal_88_edge_plate_retrieve`)

[![从桌边捏起餐盘](images/tasks/proposal_88_edge_plate_retrieve.jpg)](images/tasks/proposal_88_edge_plate_retrieve.jpg)

- **启动命令**：`revobench visualize --task proposal_88_edge_plate_retrieve`
- **DTCH**：`D4-T3-C1-H2`
- **Skills**：`Edge plate rim`
- **任务内容** 把盘沿推出桌边，从桌外绕到盘沿下方，对捏提盘，再将餐盘放回桌面。
- **关键说明** 捏稳之前，盘子重心要留在桌面范围内。全程避开杯子。

---

<a id="proposal_91_loaded_skillet_support"></a>

### 双手稳托装柠檬平底锅 · Loaded Skillet Support (`proposal_91_loaded_skillet_support`)

[![双手稳托装柠檬平底锅](images/tasks/proposal_91_loaded_skillet_support.jpg)](images/tasks/proposal_91_loaded_skillet_support.jpg)

- **启动命令**：`revobench visualize --task proposal_91_loaded_skillet_support`
- **DTCH**：`D2-T3-C3-H1`
- [下载本任务完整录像 · 0:17.1](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/proposal_91_loaded_skillet_support.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Move loaded skillet`
- **任务内容**：右手握住平底锅长柄，左手托住锅身外侧下沿，双手将装有柠檬的锅搬到石质杯垫上，待杯垫承重后再松手撤臂。
- **关键说明**：双手须共同承重，水平搬运至少 200 mm，锅身最大倾角须 ≤3°。柠檬与锅心的水平距离不得超过锅内半径的 50%，且不得碰到机器人或桌面。原生 PhysX（480 Hz）还会校验落锅后是否稳停 2 秒。双手 RevoSim MT 目标为 `Skillet`。

---

<a id="pull_jenga_block"></a>

### 抽积木叠高 · Pull Jenga Block (`pull_jenga_block`)

[![抽积木叠高](images/tasks/pull_jenga_block.jpg)](images/tasks/pull_jenga_block.jpg)

- **启动命令**：`revobench visualize --task pull_jenga_block`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:39.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/pull_jenga_block.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Probe` → `Extract` → `Stack`
- **任务内容**：右手食指试推第四层，找出能滑动的积木。左手先夹住露出的一端，再换位抽出，将积木立在桌面并松手，随后重新抓起，竖放在塔顶。
- **关键说明**：试推时检查阻力和位移。默认场景的松块在 `b_3_1`，通过程序创建会话也可选择 `b_3_0` 或传入随机种子。换抓过程中须保持积木塔稳定。

---

<a id="putt_golf_ball"></a>

### 室内高尔夫推杆 · Putt Golf Ball (`putt_golf_ball`)

[![室内高尔夫推杆 · Putt Golf Ball](images/tasks/putt_golf_ball.jpg)](images/tasks/putt_golf_ball.jpg)

- **启动命令**：`revobench visualize --task putt_golf_ball`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:15.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/putt_golf_ball.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Bimanual golf putt`
- **任务内容**：在落地式室内果岭前双臂自然伸向自由立放的推杆，双手沿掌心生命线斜握扁平握柄、双直拇指顺正面中线直指杆头，轻提杆底离地后以钟摆推击将高尔夫球送入凹陷球杯。
- **关键说明**：自由 6-DoF 推杆与 68 棱柱圆杯果岭；校验自然直腕、无多余绕转伸手、单次利落击球、球沿白线真实滚动入洞及杯底连续 2 秒稳停。

---

<a id="rotate_knob"></a>

### 旋转弹簧旋钮 · Rotate Knob (`rotate_knob`)

[![旋转弹簧旋钮](images/tasks/rotate_knob.jpg)](images/tasks/rotate_knob.jpg)

- **启动命令**：`revobench visualize --task rotate_knob`
- **DTCH**：`D2-T3-C1-H1`
- [下载本任务完整录像 · 0:15.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/rotate_knob.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Turn Knob`
- **任务内容**：左手用五个指腹握住带回位弹簧的旋钮，转到 35° 后松开。
- **关键说明**：转动过程中保持指腹受力。手指撤离后，旋钮须靠弹簧自行回到零位。

---

<a id="rotate_tube_cap"></a>

### 转动管盖并复位 · Turn and Return a Tube Cap (`rotate_tube_cap`)

[![转动管盖并复位](images/tasks/rotate_tube_cap.jpg)](images/tasks/rotate_tube_cap.jpg)

- **启动命令**：`revobench visualize --task rotate_tube_cap`
- **DTCH**：`D2-T2-C3-H1`
- **Skills**：`Rotate and return cap`
- **任务内容** 一手稳住管身，另一手把管盖转到相对目标角，再转回初始位置。
- **关键说明** 目标角允许偏差 5 度，管身位移不得超过 10 毫米。复位后保持半秒。

---

<a id="screwdriving"></a>

### 用手动棘轮拧螺钉 · Ratchet Screwdriving (`screwdriving`)

[![用手动棘轮拧螺钉](images/tasks/screwdriving.jpg)](images/tasks/screwdriving.jpg)

- **启动命令**：`revobench visualize --task screwdriving`
- **DTCH**：`D2-T3-C1-H1`
- **Skills**：`Tighten a screw with a manual ratchet`
- **任务内容** 握住棘轮螺丝刀，对准六角槽，交替进行旋紧和回程动作，再退刀。
- **关键说明** 分别检查手柄和螺钉的转角，并限制回程时螺钉的倒转量。

---

<a id="slide_utility_knife"></a>

### 推拉美工刀 · Slide Utility Knife (`slide_utility_knife`)

[![推拉美工刀](images/tasks/slide_utility_knife.jpg)](images/tasks/slide_utility_knife.jpg)

- **启动命令**：`revobench visualize --task slide_utility_knife`
- **DTCH**：`D3-T2-C3-H1`
- [下载本任务完整录像 · 0:11.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/slide_utility_knife.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Extend and Retract`
- **任务内容**：左手在桌面上稳住美工刀外壳，右手拇指推动滑块伸出刀片，再将滑块拉回，收起刀片。
- **关键说明**：刀片滑轨的总行程为 80 mm。按总行程计算，刀片最大伸出量须 ≥80%，收回后剩余伸出量须 ≤10%。原生 PhysX（480 Hz）还会校验右手拇指指腹是否持续对滑块施力。双手 RevoSim MT 目标为 `Grip + slider`。

---

<a id="solve_burr_puzzle"></a>

### 拆解鲁班锁 · Solve Burr Puzzle (`solve_burr_puzzle`)

[![拆解鲁班锁](images/tasks/solve_burr_puzzle.jpg)](images/tasks/solve_burr_puzzle.jpg)

- **启动命令**：`revobench visualize --task solve_burr_puzzle`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:51.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/solve_burr_puzzle.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Brace` → `Pull Key` → `Park Key` → `Lift Post`
- **任务内容**：从六件式鲁班锁中依次取出两根相互咬合的锁件。先将横向锁条抽出并放入托盘长槽，再将竖直锁柱提起并放入托盘方孔。
- **关键说明**：两根锁件各自入槽即完成任务。其余四根木条保留在原位，组成的核心须全程保持稳定。

---

<a id="solve_hanoi"></a>

### 三环汉诺塔 · Tower of Hanoi (`solve_hanoi`)

[![三环汉诺塔](images/tasks/solve_hanoi.jpg)](images/tasks/solve_hanoi.jpg)

- **启动命令**：`revobench visualize --task solve_hanoi`
- **DTCH**：`D1-T2-C2-H4`
- **Skills**：`Solve Hanoi`
- **任务内容** 用中柱暂存圆环，把三个圆环从左柱移到右柱。
- **关键说明** 每次只能移动柱顶的一个圆环，大环不能压在小环上。

---

<a id="sop_lab_pipetting"></a>

### 实验室移液器按压 · SOP Lab Pipetting (`sop_lab_pipetting`)

[![实验室移液器按压](images/tasks/sop_lab_pipetting.jpg)](images/tasks/sop_lab_pipetting.jpg)

- **启动命令**：`revobench visualize --task sop_lab_pipetting`
- **DTCH**：`D3-T2-C1-H2`
- [下载本任务完整录像 · 0:31.7](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/sop_lab_pipetting.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Pick Up` → `Press` → `Dock`
- **任务内容**：右手从支架取下微量移液器。**Press** 依次在试剂瓶口和样品管盖上方约 6 毫米处进行两次空载按压。**Dock** 将移液器竖直放回支架。
- **关键说明**：四指握稳器身，拇指独立按压活塞。每次按压后按钮都须完全回弹，吸头不能碰到容器。场景不模拟液体。

---

<a id="sop_module_repair"></a>

### 更换故障模块并复测 · Replace and Retest a Module (`sop_module_repair`)

[![更换故障模块并复测](images/tasks/sop_module_repair.jpg)](images/tasks/sop_module_repair.jpg)

- **启动命令**：`revobench visualize --task sop_module_repair`
- **DTCH**：`D3-T3-C3-H4`
- **Skills**：`SOP module repair`
- **任务内容** 用电批松开盖板并放到支座上，用镊子换掉故障模块，装回盖板，锁紧后按下测试键。
- **关键说明** 复测时检查状态灯，结束时检查电批和镊子是否归架。

---

<a id="sop_qc_packaging"></a>

### 扫码、盖章与封盒发运 · Scan, Stamp and Dispatch a Parcel (`sop_qc_packaging`)

[![扫码、盖章与封盒发运](images/tasks/sop_qc_packaging.jpg)](images/tasks/sop_qc_packaging.jpg)

- **启动命令**：`revobench visualize --task sop_qc_packaging`
- **DTCH**：`D3-T2-C3-H3`
- **Skills**：`Scan, stamp and dispatch a parcel`
- **任务内容** 装入产品和卡片，扫码后在卡片上盖章，归还工具，合盖并把箱子送到发运区。
- **关键说明** 随包动作在已有记录中通过 8 项业务检查中的 3 项。扫码、盖章、操作顺序、工具归位和发运未通过，碰撞检查也未通过。

---

<a id="stack_blocks"></a>

### 积木叠放 · Stack Blocks (`stack_blocks`)

[![积木叠放](images/tasks/stack_blocks.jpg)](images/tasks/stack_blocks.jpg)

- **启动命令**：`revobench visualize --task stack_blocks`
- **DTCH**：`D1-T2-C1-H2`
- [下载本任务完整录像 · 0:22.4](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/stack_blocks.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Stack Cylinder` → `Stack Cube`
- **任务内容**：右手夹起横放的胡桃木圆柱，保持同一抓握在空中将它转正，竖放在枫木底座上。随后把榉木方块放到圆柱顶端。
- **关键说明**：按彩色标记对齐，松手后检查中心偏差在 2 毫米以内、偏航角误差在 3° 以内。触觉目标从 `object_2_primitive_cylinder` 切换到 `object_1_primitive_cube`。

---

<a id="swap_dslr_lens"></a>

### 单反相机换镜头 · Swap DSLR Lens (`swap_dslr_lens`)

[![单反相机换镜头](images/tasks/swap_dslr_lens.jpg)](images/tasks/swap_dslr_lens.jpg)

- **启动命令**：`revobench visualize --task swap_dslr_lens`
- **DTCH**：`D2-T3-C3-H3`
- [下载本任务完整录像 · 0:38.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/swap_dslr_lens.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Remove 50mm` → `Mount 85mm`
- **任务内容**：左手扶稳单反机身，右手旋下 50 mm 镜头放回托座，再拿起 85 mm 镜头对准卡口装入并旋紧。
- **关键说明**：两步双手协同 PhysX 卡口换装技能，左右手分别跟踪机身与当前操作镜头（`Camera + 50mm` → `Camera + 85mm`）。

---

<a id="tie_cow_hitch"></a>

### 细绳系牛结 · Tie Cow Hitch (`tie_cow_hitch`)

[![细绳系牛结 · Tie Cow Hitch](images/tasks/tie_cow_hitch.jpg)](images/tasks/tie_cow_hitch.jpg)

- **启动命令**：`revobench visualize --task tie_cow_hitch`
- **DTCH**：`D2-T3-C4-H3`
- [下载本任务完整录像 · 0:38.8](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/tie_cow_hitch.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Tie cow hitch`
- **任务内容**：从一根搭在实木横梁上的 10 mm 双色编织绳开始。双手撑开绳环，将两条绳尾一起穿过，换手收紧牛结并贴合横梁。
- **关键说明**：60 节绳段由被动 D6 关节连接。校验两条绳尾的穿环方向和次数，松手后绳结须保持 8 秒。另用均衡、左偏和右偏三种向下载荷检查绳结是否松脱。

---

<a id="tray_carry"></a>

### 双手搬运装有食物的托盘 · Carry a Loaded Tray (`tray_carry`)

[![双手搬运装有食物的托盘](images/tasks/tray_carry.jpg)](images/tasks/tray_carry.jpg)

- **启动命令**：`revobench visualize --task tray_carry`
- **DTCH**：`D2-T3-C3-H1`
- **Skills**：`Tray and food`
- **任务内容** 双手端起托盘，搬运时保持盘面平稳，在目标位置放下。
- **关键说明** 托举期间，托盘倾角要小于 5 度，食物相对盘面的水平位移要小于 25 毫米。

---

<a id="type_text"></a>

### 键盘打字 · Type Text (`type_text`)

[![键盘打字](images/tasks/type_text.jpg)](images/tasks/type_text.jpg)

- **启动命令**：`revobench visualize --task type_text`
- **DTCH**：`D1-T2-C2-H2`
- [下载本任务完整录像 · 0:15.6](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/type_text.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`文本框` → `Type`
- **任务内容**：输入文字后点击 **Type**。双手食指敲击带有 61 个弹簧按键的键盘，显示器根据实际按键动作显示字符。
- **关键说明**：大写字母和部分符号用 Shift 组合键输入。其他 Unicode 字符通过 Fn、十六进制编码和 Enter 键输入。

---

<a id="unroll_bamboo_mat"></a>

### 双手展长竹帘 · Unroll Bamboo Mat (`unroll_bamboo_mat`)

[![双手展长竹帘 · Unroll Bamboo Mat](images/tasks/unroll_bamboo_mat.jpg)](images/tasks/unroll_bamboo_mat.jpg)

- **启动命令**：`revobench visualize --task unroll_bamboo_mat`
- **DTCH**：`D2-T3-C3-H2`
- [下载本任务完整录像 · 0:16.3](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229-76/unroll_bamboo_mat.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Unroll bamboo mat`
- **任务内容**：通过两次独立带载双手推展将 42 片被动铰链长竹帘（41 个被动转动关节）完全摊平：首推展平前半段并留下稳定余卷，双手重定位至余卷后方完成二次推展。
- **关键说明**：配备单推对照组验证余卷不会自行弹开，全过程配合双手多指 RevoSim MT 竹条压痕实时反馈。

---

<a id="wooden_labyrinth"></a>

### 木制迷宫运钢珠 · Wooden Labyrinth (`wooden_labyrinth`)

[![木制迷宫运钢珠](images/tasks/wooden_labyrinth.jpg)](images/tasks/wooden_labyrinth.jpg)

- **启动命令**：`revobench visualize --task wooden_labyrinth`
- **DTCH**：`D2-T3-C4-H2`
- [下载本任务完整录像 · 0:41.0](https://github.com/BrainCoTech/RevoBench/releases/download/viewer-skills-20261229/wooden_labyrinth.mp4) · [全部 76 项查看器录像](TASK_VIDEOS.md#viewer-skills)
- **Skills**：`Lift Board` → `Guide Marble` → `Set Down`
- **任务内容**：双手托起木制迷宫板，连续调整倾斜角度引导钢珠沿迷宫滚到终点，再将迷宫平稳放回桌面。
- **关键说明**：三步双手协同 PhysX 连续平衡技能，依靠真实钢珠与迷宫槽壁的碰撞滚动完成引导。
