# RevoBench 任务与技能总览

[English](TASKS.md) | **简体中文** · [← 返回 README](../README.zh-CN.md)

RevoBench 当前共内置 **50 个 Isaac Sim 交互式场景**，每个场景均配有内置 **Skills**，并支持头部/双腕相机与 RevoSim MT 实时触觉反馈。

> **使用说明**：运行 `revobench visualize --task <task_id>`，或在查看器顶部按字母排序的 **Scene** 下拉菜单中选择场景。多步技能会在上一步成功后自动启用下一步按钮；支持 **Run All** / **Finish All** 的场景可一键连续完成或中途续跑。随时可用鼠标 **Direct Control** 接管，或点击 **Reset scene** 恢复初始布局。除 `beanbag_toss` 由 MuJoCo 以 480 Hz 求解接触并在 Isaac Sim 中显示外，其余所有场景均在本地 Isaac Sim 5.1.0 PhysX 中运行。

## 任务索引

| # | 任务 | Task ID | Skills |
| ---: | --- | --- | --- |
| 1 | [三工位装配 · Assembly Bench](#assembly_bench) | `assembly_bench` | `Thread Nut`、`Mesh Gear`、`Insert Plug`（可任意顺序） |
| 2 | [夹面包 · Bakery Tongs](#bakery_tongs) | `bakery_tongs` | `Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs` |
| 3 | [双手沙包抛接 · Beanbag Toss](#beanbag_toss) | `beanbag_toss` | `Continuous Toss`、`Left → Right`、`Right → Left`、`Pick Up L`、`Pick Up R` |
| 4 | [夹馒头称重 · Bun Weighing](#bun_weighing) | `bun_weighing` | `Target (g)`（`12` / `24` / `36` / `50`）→ `Execute`、`Add One`、`Remove One` |
| 5 | [双手端铸铁锅 · Carry Dutch Oven](#carry_dutch_oven) | `carry_dutch_oven` | `Carry Pot` |
| 6 | [拧咖啡机手柄 · Coffee Handle Turn](#coffee_handle_turn) | `coffee_handle_turn` | `Turn Handle` → `Return Handle` |
| 7 | [指背翻币与双手抛接 · Coin Roll](#coin_roll) | `coin_roll` | `Left Hand` / `Right Hand` + `Roll Left`、`Roll Right`、`Toss to L`、`Toss to R` |
| 8 | [单手魔方还原 · Cube · Single Hand](#cube_reorient) | `cube_reorient` | `Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve` |
| 9 | [杯子挂架 · Cup Hang](#cup_hang) | `cup_hang` | `Hang Cup` |
| 10 | [合书并整理书架 · Desk Books](#desk_books) | `desk_books` | `Run All` / `Finish All` 或 `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine` |
| 11 | [收纳茶具并挂杯 · Desk Cup](#desk_cup) | `desk_cup` | `Run All` / `Finish All` 或 `Store Scoop` → `Remove Lid` → `Hang Cup` |
| 12 | [开抽屉收纳文具 · Desk Drawer](#desk_drawer) | `desk_drawer` | `Run All` / `Finish All` 或 `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer` |
| 13 | [折眼镜并入盒 · Desk Glasses](#desk_glasses) | `desk_glasses` | `Run All` / `Finish All` 或 `Fold Temples` → `Store Glasses` |
| 14 | [桌面整理并关灯 · Desk Organization](#desk_organization) | `desk_organization` | `Run All` / `Finish All` 或 `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off` |
| 15 | [盖笔帽并分类插笔 · Desk Pens](#desk_pens) | `desk_pens` | `Run All` / `Finish All` 或 `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen` |
| 16 | [DJ 打碟 · DJ Turntable](#dj_turntable) | `dj_turntable` | `DJ Set` |
| 17 | [双手骰子翻面 · Double Dice Reorient](#double_dice_reorient) | `double_dice_reorient` | `Left`（`1`–`6`）、`Right`（`1`–`6`）→ `Turn` |
| 18 | [电动螺丝刀拧螺丝 · Fasten Screw](#fasten_screw) | `fasten_screw` | `Pick Up` → `Fasten` → `Dock` |
| 19 | [折叠眼镜 · Fold Glasses](#fold_glasses) | `fold_glasses` | `Fold Temples` → `Lift & Place` |
| 20 | [文件夹收笔 · Folder Store Pen](#folder_store_pen) | `folder_store_pen` | `Lift Pen` → `Open` → `Store Pen` → `Close` |
| 21 | [桌面冰箱取饮料 · Fridge Drinks](#fridge_drinks) | `fridge_drinks` | `Open Door` → `Take Orange` → `Take Lime` → `Close Door` |
| 22 | [双手装水果 · Fruit Basket](#fruit_basket) | `fruit_basket` | `Fill Basket` |
| 23 | [锤子敲钉子 · Hammer](#hammer) | `hammer` | `Pick Up Hammer` → `Drive Nail` |
| 24 | [方销插入 · Insert Peg](#insert_peg) | `insert_peg` | `Insert Peg` |
| 25 | [插笔入筒 · Insert Pen](#insert_pen) | `insert_pen` | `Insert Pen` |
| 26 | [移液管插入容器 · Insert Pipette](#insert_pipette) | `insert_pipette` | `Insert Pipette` |
| 27 | [安装内存条并开机 · Install DIMM Power On](#install_dimm_power_on) | `install_dimm_power_on` | `Install DIMM` → `Power On` |
| 28 | [锅中取菜装碗 · Kitchen](#kitchen) | `kitchen` | `Move Potato` → `Move Meat 1` → `Move Meat 2` |
| 29 | [提水桶 · Lift Bucket](#lift_bucket) | `lift_bucket` | `Carry Bucket` |
| 30 | [双手搬纸箱 · Lift Carton](#lift_carton) | `lift_carton` | `Refresh Target`、`Move Carton` |
| 31 | [提水壶盖 · Lift Kettle Lid](#lift_kettle_lid) | `lift_kettle_lid` | `Lift Lid` → `Lower Lid` |
| 32 | [提锅盖 · Lift Pot Lid](#lift_pot_lid) | `lift_pot_lid` | `Lift Lid` → `Lower Lid` |
| 33 | [制作汉堡 · Make Burger](#make_burger) | `make_burger` | `Run All` / `Finish All` 或 `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top` |
| 34 | [盖笔帽并收纳 · Marker Capping](#marker_capping) | `marker_capping` | `Cap & Store` |
| 35 | [书架取书并摊开 · Open Book](#open_book) | `open_book` | `Take Book` → `Set Down` → `Open` |
| 36 | [落地冰箱开门 · Open Fridge](#open_fridge) | `open_fridge` | `Open Fridge` |
| 37 | [开合订书机 · Open Stapler](#open_stapler) | `open_stapler` | `Open` → `Close` |
| 38 | [单手转笔 · Pen Spin](#pen_spin) | `pen_spin` | `Grasp & Start`、`Forward`、`Reverse`、`Stop` |
| 39 | [插充电插头 · Plug Charger](#plug_charger) | `plug_charger` | `Plug In` |
| 40 | [电钻对准作业 · Power Drill](#power_drill) | `power_drill` | `Pick Up Drill` → `Align` → `Put Back` |
| 41 | [精准称重 · Precision Weighing](#precision_weighing) | `precision_weighing` | `Target (g)`（`1`–`100` 整数，默认 `50`）→ `Execute` |
| 42 | [抽积木叠高 · Pull Jenga Block](#pull_jenga_block) | `pull_jenga_block` | `Probe` → `Extract` → `Stack` |
| 43 | [Real2Sim 桌面整理 · Real2Sim Desk Tidy](#real2sim_desk_tidy) | `real2sim_desk_tidy` | `Clear Paper` → `Dock Phone` → `Hang Headphones` |
| 44 | [旋转弹簧旋钮 · Rotate Knob](#rotate_knob) | `rotate_knob` | `Turn Knob` |
| 45 | [拆解鲁班锁 · Solve Burr Puzzle](#solve_burr_puzzle) | `solve_burr_puzzle` | `Brace` → `Pull Key` → `Park Key` → `Lift Post` |
| 46 | [实验室移液器按压 · SOP Lab Pipetting](#sop_lab_pipetting) | `sop_lab_pipetting` | `Pick Up` → `Press` → `Dock` |
| 47 | [积木叠放 · Stack Blocks](#stack_blocks) | `stack_blocks` | `Stack Cube` → `Add Cylinder` |
| 48 | [单反相机换镜头 · Swap DSLR Lens](#swap_dslr_lens) | `swap_dslr_lens` | `Remove 50mm` → `Mount 85mm` |
| 49 | [键盘打字 · Type Text](#type_text) | `type_text` | `文本框` → `Type` |
| 50 | [木制迷宫运钢珠 · Wooden Labyrinth](#wooden_labyrinth) | `wooden_labyrinth` | `Lift Board` → `Guide Marble` → `Set Down` |

## 全部任务详情

---

<a id="assembly_bench"></a>

### 三工位装配 · Assembly Bench (`assembly_bench`)

[![三工位装配](images/tasks/assembly_bench.jpg)](images/tasks/assembly_bench.jpg)

- **启动命令**：`revobench visualize --task assembly_bench`
- **Skills**：`Thread Nut`、`Mesh Gear`、`Insert Plug`（可任意顺序）
- **任务内容**：同一张装配台上的三个可组合工位：**Thread Nut** 用左手拇指和食指分两段搓转螺母（每段内手臂指令固定），**Mesh Gear** 和 **Insert Plug** 用右手拇指对握依次装入 40 齿中间齿轮和带键槽插头。
- **关键说明**：在 Isaac Sim 5.1.0 PhysX（480 Hz 子步、60 Hz 闭环控制）中运行；每步完成后已装工件保留在场景中，其余未完成按钮重新启用，双手 RevoSim MT 触觉自动切换至当前工件（`nut` / `gear40` / `plug`）。在固定布局下已通过 3 个单项、6 种双项和 6 种三项组合校验（连续三项约 49.3 秒，螺母旋入约 5.36 圈、下降 21.5 毫米）。按 **Reset scene** 恢复全部工位。

---

<a id="bakery_tongs"></a>

### 夹面包 · Bakery Tongs (`bakery_tongs`)

[![夹面包](images/tasks/bakery_tongs.jpg)](images/tasks/bakery_tongs.jpg)

- **启动命令**：`revobench visualize --task bakery_tongs`
- **Skills**：`Pick Up Tongs` → `First Loaf` → `Second Loaf` → `Return Tongs`
- **任务内容**：右手从支架拿起面包夹，用拇指和其余手指直接捏合两条夹臂，依次把原味面包和芝麻面包夹到取餐托盘上，再将夹子放回支架。
- **关键说明**：固定布局下的 PhysX 接触驱动技能：两条 38 克面包均为独立自由刚体，手指放松时尾部铰链弹簧自动撑开夹口。每次搬运均校验双侧夹口同时夹住悬空面包，以及松夹后托盘稳稳承托。

---

<a id="beanbag_toss"></a>

### 双手沙包抛接 · Beanbag Toss (`beanbag_toss`)

[![双手沙包抛接](images/tasks/beanbag_toss.jpg)](images/tasks/beanbag_toss.jpg)

- **启动命令**：`revobench visualize --task beanbag_toss`
- **Skills**：`Continuous Toss`、`Left → Right`、`Right → Left`、`Pick Up L`、`Pick Up R`
- **任务内容**：在机器人左右掌间单次抛接沙包、从桌面左右固定点拾起并翻腕托稳，或点击 **Continuous Toss** 从当前持包手（初次从右手）连续换手抛接 6 次。左右均以机器人自身为准。
- **关键说明**：五个按钮共用同一个 60 Hz 视触觉 DAgger 学生策略，输入仅为头部 256×192 RGB 图像、双手各 6 路法向载荷（五指与掌心，单位 N）及自身历史指令，不接收物体真值、实测关节角、按钮或示范视频。接触由 MuJoCo 以 480 Hz 求解、Isaac Sim 实时显示；连续点击时保留沙包状态与策略记忆，掉包后点 **Reset scene** 重置。

---

<a id="bun_weighing"></a>

### 夹馒头称重 · Bun Weighing (`bun_weighing`)

[![夹馒头称重](images/tasks/bun_weighing.jpg)](images/tasks/bun_weighing.jpg)

- **启动命令**：`revobench visualize --task bun_weighing`
- **Skills**：`Target (g)`（`12` / `24` / `36` / `50`）→ `Execute`、`Add One`、`Remove One`
- **任务内容**：右手拿起带拇指推杆的回弹夹，在餐盘和电子秤之间搬运馒头（前 3 个各 12 克、第 4 个 14 克）：可用 **Execute** 按目标克数（12 / 24 / 36 / 50 g，默认 36 g）从空秤自动称重，也可用 **Add One** / **Remove One** 沿用当前秤重逐个增减。
- **关键说明**：四指握柄、拇指按压推杆闭合夹口，松手由弹簧复张；手、夹子与馒头间纯靠 PhysX 物理接触传力。每次搬运校验双口悬空夹持，松夹后等待 0.5 秒稳定读数（均值误差不超过 0.25 克）；单步之间悬停待命，完成后自动归还夹子。

---

<a id="carry_dutch_oven"></a>

### 双手端铸铁锅 · Carry Dutch Oven (`carry_dutch_oven`)

[![双手端铸铁锅](images/tasks/carry_dutch_oven.jpg)](images/tasks/carry_dutch_oven.jpg)

- **启动命令**：`revobench visualize --task carry_dutch_oven`
- **Skills**：`Carry Pot`
- **任务内容**：双手同步握住铸铁锅两侧提耳，将锅抬离桌面并移至右前方放稳后松手。
- **关键说明**：基于 PhysX 真实接触的双手搬运技能，无隐藏绑定，校验双手协同抬起与平稳落桌。

---

<a id="coffee_handle_turn"></a>

### 拧咖啡机手柄 · Coffee Handle Turn (`coffee_handle_turn`)

[![拧咖啡机手柄](images/tasks/coffee_handle_turn.jpg)](images/tasks/coffee_handle_turn.jpg)

- **启动命令**：`revobench visualize --task coffee_handle_turn`
- **Skills**：`Turn Handle` → `Return Handle`
- **任务内容**：右手夹住意式咖啡机手柄，沿圆弧转动约 30° 到位，再按需转回原位并松手。
- **关键说明**：两步接触驱动的 PhysX 铰链操作技能，完成 **Turn Handle** 后解锁 **Return Handle**。

---

<a id="coin_roll"></a>

### 指背翻币与双手抛接 · Coin Roll (`coin_roll`)

[![指背翻币与双手抛接](images/tasks/coin_roll.jpg)](images/tasks/coin_roll.jpg)

- **启动命令**：`revobench visualize --task coin_roll`
- **Skills**：`Left Hand` / `Right Hand` + `Roll Left`、`Roll Right`、`Toss to L`、`Toss to R`
- **任务内容**：让硬币沿四指指背连续翻面三次，并直接抛给对侧手接稳与回抛。可直接点 **Toss to L** / **Toss to R**（字母指接币手）完成往返，也可先选 **Left Hand** / **Right Hand** 再点 **Roll Left** / **Roll Right** 自由组合，翻币途中可预约抛接。
- **关键说明**：在 Isaac Sim 5.1.0 PhysX（480 Hz 接触、60 Hz 固定起点离线开环规划，非 RL）中运行，查看器实时校验指背承托顺序、翻面、腾空与接稳，衔接动作沿用同一枚自由刚体硬币。食指抛出后支持回抛，小指抛出接稳即止；掉币后点 **Reset scene** 重试。

---

<a id="cube_reorient"></a>

### 单手魔方还原 · Cube · Single Hand (`cube_reorient`)

[![单手魔方还原](images/tasks/cube_reorient.jpg)](images/tasks/cube_reorient.jpg)

- **启动命令**：`revobench visualize --task cube_reorient`
- **Skills**：`Examples` / `Random 3` / `Random 6` → `Scramble` → `Solve`
- **任务内容**：先按预设样例或随机 3/6 步打乱魔方，再由右手在掌中连续翻转魔方并逐层拧动还原，双臂伴随自然协同运动。
- **关键说明**：结合 Kociemba 求解器与内置 PyTorch 翻转策略（`teacher.pt`），可在右侧实时查看十指视触觉和双手压阻分布。

---

<a id="cup_hang"></a>

### 杯子挂架 · Cup Hang (`cup_hang`)

[![杯子挂架](images/tasks/cup_hang.jpg)](images/tasks/cup_hang.jpg)

- **启动命令**：`revobench visualize --task cup_hang`
- **Skills**：`Hang Cup`
- **任务内容**：拿起桌面上的杯子，翻转杯口套到木质杯架支杆上，确认杯架承重后再松手撤回。
- **关键说明**：基于 PhysX 真实接触校验杯架承托状态，确保松手后杯子稳挂不掉落。

---

<a id="desk_books"></a>

### 合书并整理书架 · Desk Books (`desk_books`)

[![合书并整理书架](images/tasks/desk_books.jpg)](images/tasks/desk_books.jpg)

- **启动命令**：`revobench visualize --task desk_books`
- [下载本任务完整录像 · 0:59.1](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_books.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Close Book` → `Shelve Orbit` → `Shelve Atlas` → `Shelve Alpine`
- **任务内容**：先合上横跨在另外两本书上的敞开精装书，再用双手依次将三本书平放叠进低书架。
- **关键说明**：六个可组合 **Desk** 整理场景之一；支持 **Run All** 连续完成、按步单独执行或中途点 **Finish All** 续跑，每步继承上一步物理状态，触觉目标依次切换至 `cover`、`book`、`atlas`、`alpine`。

---

<a id="desk_cup"></a>

### 收纳茶具并挂杯 · Desk Cup (`desk_cup`)

[![收纳茶具并挂杯](images/tasks/desk_cup.jpg)](images/tasks/desk_cup.jpg)

- **启动命令**：`revobench visualize --task desk_cup`
- [下载本任务完整录像 · 1:25.7](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_cup.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Store Scoop` → `Remove Lid` → `Hang Cup`
- **任务内容**：依次将茶勺和杯盖放入托盘的两个收纳格，再拿起杯子翻转并挂上桌面杯架。
- **关键说明**：可组合 **Desk** 场景，支持分步及 **Run All** / **Finish All** 连续执行，步间延续真实物理状态，触觉目标按步切换至茶勺、杯盖和杯子。

---

<a id="desk_drawer"></a>

### 开抽屉收纳文具 · Desk Drawer (`desk_drawer`)

[![开抽屉收纳文具](images/tasks/desk_drawer.jpg)](images/tasks/desk_drawer.jpg)

- **启动命令**：`revobench visualize --task desk_drawer`
- [下载本任务完整录像 · 0:45.2](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_drawer.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Clear Paper` → `Open Drawer` → `Store Eraser` → `Store Stapler` → `Close Drawer`
- **任务内容**：清走挡在抽屉前的纸团，拉开抽屉，左手放入橡皮、右手放入小型订书机，最后推回抽屉关紧。
- **关键说明**：五步可组合 **Desk** 场景，抽屉为真实滑动副，支持 **Run All** / **Finish All** 衔接执行，并自动切换触觉跟踪目标。

---

<a id="desk_glasses"></a>

### 折眼镜并入盒 · Desk Glasses (`desk_glasses`)

[![折眼镜并入盒](images/tasks/desk_glasses.jpg)](images/tasks/desk_glasses.jpg)

- **启动命令**：`revobench visualize --task desk_glasses`
- [下载本任务完整录像 · 0:30.3](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_glasses.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Fold Temples` → `Store Glasses`
- **任务内容**：折起眼镜两侧镜腿，双手夹住镜框两端，将折叠好的眼镜平稳放入敞开的浅眼镜盒中。
- **关键说明**：可组合 **Desk** 场景，镜腿带真实铰链，校验眼镜稳妥落盒，支持 **Run All** / **Finish All**。

---

<a id="desk_organization"></a>

### 桌面整理并关灯 · Desk Organization (`desk_organization`)

[![桌面整理并关灯](images/tasks/desk_organization.jpg)](images/tasks/desk_organization.jpg)

- **启动命令**：`revobench visualize --task desk_organization`
- **Skills**：`Run All` / `Finish All` 或 `Paper 1` → `Paper 2` → `Phone` → `Headphones` → `Light Off`
- **任务内容**：分两次将桌面纸团丢入垃圾桶，手机归入充电座，耳机挂上支架，最后用左手食指按下弹簧开关关灯。
- **关键说明**：五步可组合 **Desk** 场景，包含真实的弹簧开关触发与灯光响应，支持 **Run All** / **Finish All** 及按步切换触觉目标。

---

<a id="desk_pens"></a>

### 盖笔帽并分类插笔 · Desk Pens (`desk_pens`)

[![盖笔帽并分类插笔](images/tasks/desk_pens.jpg)](images/tasks/desk_pens.jpg)

- **启动命令**：`revobench visualize --task desk_pens`
- [下载本任务完整录像 · 1:22.5](https://github.com/BrainCoTech/RevoBench/releases/download/desk-skills-20261224/desk_pens.mp4) · [五项收纳合辑](TASK_VIDEOS.md#desk-skills)
- **Skills**：`Run All` / `Finish All` 或 `Cap & Store` → `Blue Pen` → `Amber Pen` → `Green Pen`
- **任务内容**：先用双手给散落的记号笔盖上笔帽并放入笔筒，再将蓝、琥珀、绿三支散落的笔依次插进对应颜色的收纳格。
- **关键说明**：四步可组合 **Desk** 场景，融合双手盖帽与分色插笔，支持 **Run All** / **Finish All** 并按步跟踪每支笔的触觉。

---

<a id="dj_turntable"></a>

### DJ 打碟 · DJ Turntable (`dj_turntable`)

[![DJ 打碟](images/tasks/dj_turntable.jpg)](images/tasks/dj_turntable.jpg)

- **启动命令**：`revobench visualize --task dj_turntable`
- **Skills**：`DJ Set`
- **任务内容**：左手放在唱盘上来回搓碟，同时右手依次敲击四个节奏鼓垫。
- **关键说明**：双手异步协同的 PhysX 接触驱动技能，同时演示左手连续摩擦与右手离散按键。

---

<a id="double_dice_reorient"></a>

### 双手骰子翻面 · Double Dice Reorient (`double_dice_reorient`)

[![双手骰子翻面](images/tasks/double_dice_reorient.jpg)](images/tasks/double_dice_reorient.jpg)

- **启动命令**：`revobench visualize --task double_dice_reorient`
- **Skills**：`Left`（`1`–`6`）、`Right`（`1`–`6`）→ `Turn`
- **任务内容**：分别为左右两颗骰子指定目标朝上点数（1–6），双手同步转动骰子至指定朝向。
- **关键说明**：带交互参数的 PhysX 接触技能，松手后自动校验两颗骰子实际朝上的点数是否与目标一致。

---

<a id="fasten_screw"></a>

### 电动螺丝刀拧螺丝 · Fasten Screw (`fasten_screw`)

[![电动螺丝刀拧螺丝](images/tasks/fasten_screw.jpg)](images/tasks/fasten_screw.jpg)

- **启动命令**：`revobench visualize --task fasten_screw`
- **Skills**：`Pick Up` → `Fasten` → `Dock`
- **任务内容**：从支架取出电动螺丝刀，对准螺钉并按下开关拧紧，再将螺丝刀放回支架。
- **关键说明**：三步接触驱动的 PhysX 工具使用技能，按顺序逐级解锁并校验工具归位。

---

<a id="fold_glasses"></a>

### 折叠眼镜 · Fold Glasses (`fold_glasses`)

[![折叠眼镜](images/tasks/fold_glasses.jpg)](images/tasks/fold_glasses.jpg)

- **启动命令**：`revobench visualize --task fold_glasses`
- **Skills**：`Fold Temples` → `Lift & Place`
- **任务内容**：两只食指先将左右镜腿向内合拢，再双手夹起镜框抬离桌面并放回。
- **关键说明**：两步 PhysX 技能，左右手分别跟踪各自接触的镜腿，第二步自动切换触觉目标至镜框。

---

<a id="folder_store_pen"></a>

### 文件夹收笔 · Folder Store Pen (`folder_store_pen`)

[![文件夹收笔](images/tasks/folder_store_pen.jpg)](images/tasks/folder_store_pen.jpg)

- **启动命令**：`revobench visualize --task folder_store_pen`
- **Skills**：`Lift Pen` → `Open` → `Store Pen` → `Close`
- **任务内容**：右手夹起桌面上的笔，左手翻开文件夹封面，将笔放入夹内后再合上封面。
- **关键说明**：四步双手协同 PhysX 技能，按步骤在笔杆与文件夹封面间切换触觉目标。

---

<a id="fridge_drinks"></a>

### 桌面冰箱取饮料 · Fridge Drinks (`fridge_drinks`)

[![桌面冰箱取饮料](images/tasks/fridge_drinks.jpg)](images/tasks/fridge_drinks.jpg)

- **启动命令**：`revobench visualize --task fridge_drinks`
- **Skills**：`Open Door` → `Take Orange` → `Take Lime` → `Close Door`
- **任务内容**：右手抓住竖把手将桌面小冰箱门拉开约 80°，左手依次取出橙汁和青柠饮料直立放在桌上，最后右手推把手关紧冰箱门。
- **关键说明**：采用五次 B 样条平滑手臂过渡（放完橙汁后顺势伸向青柠瓶，减少无效收臂），全程 PhysX 真实接触驱动，校验悬空抓取、双瓶直立稳放及门轴被动闭合；触觉目标依次切换至门、橙汁、青柠瓶和门。

---

<a id="fruit_basket"></a>

### 双手装水果 · Fruit Basket (`fruit_basket`)

[![双手装水果](images/tasks/fruit_basket.jpg)](images/tasks/fruit_basket.jpg)

- **启动命令**：`revobench visualize --task fruit_basket`
- **Skills**：`Fill Basket`
- **任务内容**：左右手交替协同抓起五种水果（苹果、柠檬、青柠、橘子、梨）并依次放入藤篮，一只手运送时另一只手提前伸向下一颗。
- **关键说明**：固定布局下的 PhysX 技能，五颗水果与藤篮均为自由刚体；校验拇指与对侧指尖夹持越过篮沿，松手后藤篮直立且五颗水果全部停稳于篮沿以下，触觉面板按顺序跟踪当前水果。

---

<a id="hammer"></a>

### 锤子敲钉子 · Hammer (`hammer`)

[![锤子敲钉子](images/tasks/hammer.jpg)](images/tasks/hammer.jpg)

- **启动命令**：`revobench visualize --task hammer`
- **Skills**：`Pick Up Hammer` → `Drive Nail`
- **任务内容**：握住锤柄抬起锤子，将锤头对准木块上的钉子并将其敲入。
- **关键说明**：两步接触驱动的 PhysX 工具操作技能，完成握持抬起后解锁敲击动作。

---

<a id="insert_peg"></a>

### 方销插入 · Insert Peg (`insert_peg`)

[![方销插入](images/tasks/insert_peg.jpg)](images/tasks/insert_peg.jpg)

- **启动命令**：`revobench visualize --task insert_peg`
- **Skills**：`Insert Peg`
- **任务内容**：夹起桌面上的方形销钉，转腕 90° 对准底座方孔后平稳插入。
- **关键说明**：接触驱动的 PhysX 精密插装技能，需要先完成姿态对准再沿轴向插入。

---

<a id="insert_pen"></a>

### 插笔入筒 · Insert Pen (`insert_pen`)

[![插笔入筒](images/tasks/insert_pen.jpg)](images/tasks/insert_pen.jpg)

- **启动命令**：`revobench visualize --task insert_pen`
- **Skills**：`Insert Pen`
- **任务内容**：夹起平放的笔，转腕立起后放入笔筒并松手。
- **关键说明**：单步 PhysX 抓取、转姿与插入技能，松手后由笔筒真实物理承托。

---

<a id="insert_pipette"></a>

### 移液管插入容器 · Insert Pipette (`insert_pipette`)

[![移液管插入容器](images/tasks/insert_pipette.jpg)](images/tasks/insert_pipette.jpg)

- **启动命令**：`revobench visualize --task insert_pipette`
- **Skills**：`Insert Pipette`
- **任务内容**：从支架夹起移液管，转至竖直姿态后将管尖伸入玻璃容器并保持稳握。
- **关键说明**：精密 PhysX 接触操作技能，校验移液管竖直对准并无碰撞进入容器口。

---

<a id="install_dimm_power_on"></a>

### 安装内存条并开机 · Install DIMM Power On (`install_dimm_power_on`)

[![安装内存条并开机](images/tasks/install_dimm_power_on.jpg)](images/tasks/install_dimm_power_on.jpg)

- **启动命令**：`revobench visualize --task install_dimm_power_on`
- **Skills**：`Install DIMM` → `Power On`
- **任务内容**：查看器默认启动场景：双手取出内存条对准主板插槽压入坐稳，确认后由右手食指按下机箱电源键，点亮灯带并启动风扇。
- **关键说明**：两步 PhysX 技能，确认内存条安装到位后解锁 **Power On**，触觉目标自动从 `dimm` 切换为 `power_cap`。

---

<a id="kitchen"></a>

### 锅中取菜装碗 · Kitchen (`kitchen`)

[![锅中取菜装碗](images/tasks/kitchen.jpg)](images/tasks/kitchen.jpg)

- **启动命令**：`revobench visualize --task kitchen`
- **Skills**：`Move Potato` → `Move Meat 1` → `Move Meat 2`
- **任务内容**：从平底锅中依次夹起一块土豆和两块肉，分别转运放入旁边的碗中。
- **关键说明**：三步 PhysX 接触搬运技能，触觉面板按步骤自动跟踪当前食材对象。

---

<a id="lift_bucket"></a>

### 提水桶 · Lift Bucket (`lift_bucket`)

[![提水桶](images/tasks/lift_bucket.jpg)](images/tasks/lift_bucket.jpg)

- **启动命令**：`revobench visualize --task lift_bucket`
- **Skills**：`Carry Bucket`
- **任务内容**：先提起水桶的活动提手，将水桶搬动至目标位置放稳后再松手。
- **关键说明**：带活动提手铰链的 PhysX 接触搬运技能，校验松手后水桶保持直立平稳。

---

<a id="lift_carton"></a>

### 双手搬纸箱 · Lift Carton (`lift_carton`)

[![双手搬纸箱](images/tasks/lift_carton.jpg)](images/tasks/lift_carton.jpg)

- **启动命令**：`revobench visualize --task lift_carton`
- **Skills**：`Refresh Target`、`Move Carton`
- **任务内容**：双手合抱抬起纸箱并搬运至目标标记位放稳；搬运前可随时点 **Refresh Target** 刷新目标位置与朝向。
- **关键说明**：支持在可达工作空间内随机刷新目标位姿，全程 PhysX 接触校验双手合抱与落位稳定性。

---

<a id="lift_kettle_lid"></a>

### 提水壶盖 · Lift Kettle Lid (`lift_kettle_lid`)

[![提水壶盖](images/tasks/lift_kettle_lid.jpg)](images/tasks/lift_kettle_lid.jpg)

- **启动命令**：`revobench visualize --task lift_kettle_lid`
- **Skills**：`Lift Lid` → `Lower Lid`
- **任务内容**：右手拇指和食指捏住水壶盖提钮将盖子提起，再平稳放回壶口并松手。
- **关键说明**：两步 PhysX 捏持技能，实时校验双指接触力与归位坐稳状态。

---

<a id="lift_pot_lid"></a>

### 提锅盖 · Lift Pot Lid (`lift_pot_lid`)

[![提锅盖](images/tasks/lift_pot_lid.jpg)](images/tasks/lift_pot_lid.jpg)

- **启动命令**：`revobench visualize --task lift_pot_lid`
- **Skills**：`Lift Lid` → `Lower Lid`
- **任务内容**：右手握住锅盖提手将锅盖提起，随后放回锅口并松手撤回。
- **关键说明**：两步 PhysX 接触技能，校验提起过程中的防滑持握与放回后平稳落座。

---

<a id="make_burger"></a>

### 制作汉堡 · Make Burger (`make_burger`)

[![制作汉堡](images/tasks/make_burger.jpg)](images/tasks/make_burger.jpg)

- **启动命令**：`revobench visualize --task make_burger`
- **Skills**：`Run All` / `Finish All` 或 `Base` → `Patty` → `Cheese` → `Tomato` → `Lettuce` → `Top`
- **任务内容**：从六个独立餐盘中依次抓取食材叠放至中央装盘位：底面包、肉饼、芝士、番茄、生菜、芝麻顶包。点 **Run All** 可双臂交错连续制作（一只手叠放时另一只手已提前伸向下一盘），也可逐层点击并随时点 **Finish All** 续完。
- **关键说明**：采用五次 B 样条平滑轨迹与双臂交错调度（六层全程约 19.0 秒，无双臂碰撞）。六层食材均为独立 PhysX 刚体，逐层校验承托稳定性并自动切换触觉跟踪目标。

---

<a id="marker_capping"></a>

### 盖笔帽并收纳 · Marker Capping (`marker_capping`)

[![盖笔帽并收纳](images/tasks/marker_capping.jpg)](images/tasks/marker_capping.jpg)

- **启动命令**：`revobench visualize --task marker_capping`
- **Skills**：`Cap & Store`
- **任务内容**：左手捏起桌上的记号笔、右手捏起红色笔盖，双手转腕对准笔尖与盖口并盖紧，右手松开后左手将笔尾朝下放入笔筒。
- **关键说明**：固定布局下的 PhysX 技能，笔杆、空心笔盖与笔筒均为独立刚体；校验盖口贴近止口、搬运中笔盖不脱落以及撤臂后笔筒稳稳托住，触觉面板跟踪笔杆。

---

<a id="open_book"></a>

### 书架取书并摊开 · Open Book (`open_book`)

[![书架取书并摊开](images/tasks/open_book.jpg)](images/tasks/open_book.jpg)

- **启动命令**：`revobench visualize --task open_book`
- **Skills**：`Take Book` → `Set Down` → `Open`
- **任务内容**：双手从斜放 8° 的书架上抽出精装书，放到机器人面前的桌面，随后左手扶住书脊、右手从封面边缘下方勾起并将书摊平至 180°。
- **关键说明**：三步 PhysX 接触技能，采用被动书脊铰链（暂不支持逐页翻动）；校验离架抽出与摊平后两半书体均由桌面平稳承托，触觉目标自动从书体切换至封面。

---

<a id="open_fridge"></a>

### 落地冰箱开门 · Open Fridge (`open_fridge`)

[![落地冰箱开门](images/tasks/open_fridge.jpg)](images/tasks/open_fridge.jpg)

- **启动命令**：`revobench visualize --task open_fridge`
- **Skills**：`Open Fridge`
- **任务内容**：机器人正面面向落地双门冰箱，右手手指勾住竖把手后方，沿圆弧将上层冷藏门拉开约 60° 后松手，下层冷冻门保持关闭。
- **关键说明**：带被动阻尼铰链的 PhysX 接触技能；执行期间校验多指与把手接触，撤臂后门须停稳在至少 50° 开度，点 **Reset scene** 恢复关门状态。

---

<a id="open_stapler"></a>

### 开合订书机 · Open Stapler (`open_stapler`)

[![开合订书机](images/tasks/open_stapler.jpg)](images/tasks/open_stapler.jpg)

- **启动命令**：`revobench visualize --task open_stapler`
- **Skills**：`Open` → `Close`
- **任务内容**：右手捏起并掀开订书机上盖铰链，再按需将其合拢并松手。
- **关键说明**：两步 PhysX 铰链机构接触技能，校验掀开时的稳定捏持与合盖到位。

---

<a id="pen_spin"></a>

### 单手转笔 · Pen Spin (`pen_spin`)

[![单手转笔](images/tasks/pen_spin.jpg)](images/tasks/pen_spin.jpg)

- **启动命令**：`revobench visualize --task pen_spin`
- **Skills**：`Grasp & Start`、`Forward`、`Reverse`、`Stop`
- **任务内容**：右手抓起笔并开始连续掌中转笔，运行中可随时点击 **Forward**、**Reverse** 或 **Stop** 切换旋转方向或制动停稳。
- **关键说明**：由内置 ONNX 强化学习策略（`policy_v40.onnx`）实时驱动，支持在右侧同步查看指尖与掌面触觉反馈。

---

<a id="plug_charger"></a>

### 插充电插头 · Plug Charger (`plug_charger`)

[![插充电插头](images/tasks/plug_charger.jpg)](images/tasks/plug_charger.jpg)

- **启动命令**：`revobench visualize --task plug_charger`
- **Skills**：`Plug In`
- **任务内容**：左手夹起充电器插头，对准插孔平稳插入到位后松手。
- **关键说明**：单步接触驱动的 PhysX 插装技能，校验对准精度与平稳插入。

---

<a id="power_drill"></a>

### 电钻对准作业 · Power Drill (`power_drill`)

[![电钻对准作业](images/tasks/power_drill.jpg)](images/tasks/power_drill.jpg)

- **启动命令**：`revobench visualize --task power_drill`
- **Skills**：`Pick Up Drill` → `Align` → `Put Back`
- **任务内容**：从桌面握起手持电钻，将钻头朝下对准目标木板上方悬停，再将电钻稳放回桌面并松手。
- **关键说明**：三步 PhysX 工具操作技能，依次校验抓起、对准悬停与直立归位。

---

<a id="precision_weighing"></a>

### 精准称重 · Precision Weighing (`precision_weighing`)

[![精准称重](images/tasks/precision_weighing.jpg)](images/tasks/precision_weighing.jpg)

- **启动命令**：`revobench visualize --task precision_weighing`
- **Skills**：`Target (g)`（`1`–`100` 整数，默认 `50`）→ `Execute`
- **任务内容**：秤自动去皮后，左手食指推动每次 8 颗金色珠（8 g）的粗加量勺，右手食指推动每次 1 颗青色珠（1 g）的微调量勺，按目标克数闭环加料至 1–100 g。
- **关键说明**：闭环 PhysX 称重控制：每次加料后等待读数稳定再决定下一勺，界面显示滤去瞬时落珠冲击；撤臂后要求原始读数稳定 0.5 秒、平均误差 ≤ 0.25 克且盘内珠数一致，卡料、洒落或超重均报错。

---

<a id="pull_jenga_block"></a>

### 抽积木叠高 · Pull Jenga Block (`pull_jenga_block`)

[![抽积木叠高](images/tasks/pull_jenga_block.jpg)](images/tasks/pull_jenga_block.jpg)

- **启动命令**：`revobench visualize --task pull_jenga_block`
- **Skills**：`Probe` → `Extract` → `Stack`
- **任务内容**：右手食指试探并推出积木塔中松动的一块，左手将其平稳抽出并立放到塔顶。
- **关键说明**：三步双手协同 PhysX 精细接触技能，校验试探推出、抽出与堆叠全过程不倒塔。

---

<a id="real2sim_desk_tidy"></a>

### Real2Sim 桌面整理 · Real2Sim Desk Tidy (`real2sim_desk_tidy`)

[![Real2Sim 桌面整理](images/tasks/real2sim_desk_tidy.jpg)](images/tasks/real2sim_desk_tidy.jpg)

- **启动命令**：`revobench visualize --task real2sim_desk_tidy`
- **Skills**：`Clear Paper` → `Dock Phone` → `Hang Headphones`
- **任务内容**：将两个纸团依次投入垃圾桶，手机放到充电座上，再把头戴式耳机挂上桌面支架。
- **关键说明**：三步 Real2Sim PhysX 桌面整理技能，校验耳机松手后由支架持续稳妥承托。

---

<a id="rotate_knob"></a>

### 旋转弹簧旋钮 · Rotate Knob (`rotate_knob`)

[![旋转弹簧旋钮](images/tasks/rotate_knob.jpg)](images/tasks/rotate_knob.jpg)

- **启动命令**：`revobench visualize --task rotate_knob`
- **Skills**：`Turn Knob`
- **任务内容**：夹住控制面板上的旋钮并旋转至目标角度，松手后由内部弹簧自动回位。
- **关键说明**：带弹簧回位关节的单步 PhysX 接触技能，校验旋转到位与松手复原。

---

<a id="solve_burr_puzzle"></a>

### 拆解鲁班锁 · Solve Burr Puzzle (`solve_burr_puzzle`)

[![拆解鲁班锁](images/tasks/solve_burr_puzzle.jpg)](images/tasks/solve_burr_puzzle.jpg)

- **启动命令**：`revobench visualize --task solve_burr_puzzle`
- **Skills**：`Brace` → `Pull Key` → `Park Key` → `Lift Post`
- **任务内容**：一只手稳住六根木条组成的鲁班锁框架，抽出横向锁条放入托槽，再提起竖直锁柱放进方孔托座。
- **关键说明**：四步双手协同 PhysX 拆解技能，校验撤出锁件时其余框架木条保持稳定；当前仅演示拆解，暂不含重新组装。

---

<a id="sop_lab_pipetting"></a>

### 实验室移液器按压 · SOP Lab Pipetting (`sop_lab_pipetting`)

[![实验室移液器按压](images/tasks/sop_lab_pipetting.jpg)](images/tasks/sop_lab_pipetting.jpg)

- **启动命令**：`revobench visualize --task sop_lab_pipetting`
- **Skills**：`Pick Up` → `Press` → `Dock`
- **任务内容**：从实验架拿起微量移液器，用拇指按压并松开顶部弹簧按钮，再将移液器放回支架。
- **关键说明**：三步 PhysX 机械操作技能，触觉目标在 `micropipette` 与 `plunger` 间切换；仅演示空载机械动作，不含液体仿真。

---

<a id="stack_blocks"></a>

### 积木叠放 · Stack Blocks (`stack_blocks`)

[![积木叠放](images/tasks/stack_blocks.jpg)](images/tasks/stack_blocks.jpg)

- **启动命令**：`revobench visualize --task stack_blocks`
- **Skills**：`Stack Cube` → `Add Cylinder`
- **任务内容**：先夹起方块叠放到基础块上，再将圆柱平稳叠放到方块顶部。
- **关键说明**：两步 PhysX 接触堆叠技能，按步解锁并在方块与圆柱间自动切换触觉目标。

---

<a id="swap_dslr_lens"></a>

### 单反相机换镜头 · Swap DSLR Lens (`swap_dslr_lens`)

[![单反相机换镜头](images/tasks/swap_dslr_lens.jpg)](images/tasks/swap_dslr_lens.jpg)

- **启动命令**：`revobench visualize --task swap_dslr_lens`
- **Skills**：`Remove 50mm` → `Mount 85mm`
- **任务内容**：左手扶稳单反机身，右手旋下 50 mm 镜头放回托座，再拿起 85 mm 镜头对准卡口装入并旋紧。
- **关键说明**：两步双手协同 PhysX 卡口换装技能，左右手分别跟踪机身与当前操作镜头（`Camera + 50mm` → `Camera + 85mm`）。

---

<a id="type_text"></a>

### 键盘打字 · Type Text (`type_text`)

[![键盘打字](images/tasks/type_text.jpg)](images/tasks/type_text.jpg)

- **启动命令**：`revobench visualize --task type_text`
- **Skills**：`文本框` → `Type`
- **任务内容**：在输入框中输入任意文本并点击 **Type**，机器人双手按压桌面实体键盘，每次按键实时显示在场景显示器上。
- **关键说明**：带自由文本输入的 PhysX 按键技能，逐键物理按压触发并在仿真屏幕同步输出。

---

<a id="wooden_labyrinth"></a>

### 木制迷宫运钢珠 · Wooden Labyrinth (`wooden_labyrinth`)

[![木制迷宫运钢珠](images/tasks/wooden_labyrinth.jpg)](images/tasks/wooden_labyrinth.jpg)

- **启动命令**：`revobench visualize --task wooden_labyrinth`
- **Skills**：`Lift Board` → `Guide Marble` → `Set Down`
- **任务内容**：双手托起木制迷宫板，连续调整倾斜角度引导钢珠沿迷宫滚到终点，再将迷宫平稳放回桌面。
- **关键说明**：三步双手协同 PhysX 连续平衡技能，依靠真实钢珠与迷宫槽壁的碰撞滚动完成引导。
