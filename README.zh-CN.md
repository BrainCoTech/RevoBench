# RevoBench

[English](README.md) | **简体中文**

[![RevoBench 76 个任务与技能总览](https://img.shields.io/badge/RevoBench-76%20%E4%B8%AA%E4%BB%BB%E5%8A%A1%E4%B8%8E%E6%8A%80%E8%83%BD-0A66C2?style=for-the-badge)](docs/TASKS.zh-CN.md)
[![RevoBench 官网](https://img.shields.io/badge/RevoBench-%E5%AE%98%E7%BD%91-2EA44F?style=for-the-badge)](https://braincotech.github.io/revobench-web/)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1.0-76B900?style=for-the-badge)](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/)
[![License](https://img.shields.io/badge/License-Apache%202.0-555555?style=for-the-badge)](LICENSE)

[**76 个内置场景 · 原生查看器录像（1× 自适应 PiP）**](docs/TASK_VIDEOS.md)<br>
[新增 6 项任务与录像](https://github.com/BrainCoTech/RevoBench/releases/tag/viewer-skills-20261229-76) · [全部 76 项录像](docs/TASK_VIDEOS.md#viewer-skills) · [Blender 历史存档（列出 24 条，1.5 倍速）](docs/TASK_VIDEOS.md#blender-25)

[任务与技能总览](docs/TASKS.zh-CN.md) · [任务能力分类与 DTCH 评分规范](docs/TASK_TAXONOMY.md) · [贡献指南](CONTRIBUTING.md) · [RevoBench 官网](https://braincotech.github.io/revobench-web/) · [跨场景操作演示](https://braincotech.github.io/revobench-web/#scenes) · [发布路线图](#release-roadmap)

**RevoBench 是面向具身智能体的双手灵巧操作与触觉评测基准。** 在精细操作中，手指常常会挡住相机视野，让接触细节难以看清。我们希望通过 RevoBench 研究机器人如何结合视觉和触觉，协调双手，及时调整抓握姿态。

本仓库提供基于 Isaac Sim 的交互式查看器。在 Ubuntu 上运行 `revobench visualize`，就可以用鼠标控制 RevoTron 的双臂和手指，也可以让机器人执行内置技能。你可以从头部和腕部相机观察双手的动作，再切到触觉面板，查看指尖的接触位置，以及手指和掌面的压力分布如何随动作变化。

查看完整的[**任务与技能总览**](docs/TASKS.zh-CN.md)，了解全部 76 个内置场景的截图、技能按钮与使用说明；也可以在官网的[任务库](https://braincotech.github.io/revobench-web/#tasks)查看最新进展。

[![机器人右手握住魔方，右侧显示十指标记位移、接触深度和双手压阻点阵，下方是手动控制与技能按钮](docs/images/cube-reorient.png)](docs/images/cube-reorient.png)

右侧 **Tactile** 面板上方显示指尖的标记位移和接触深度，下方的点阵显示双手的压阻响应。

| 相机视角 | 指尖触觉 | 技能交互 |
| :---: | :---: | :---: |
| [![双手抬起纸箱，右侧显示头部和两侧腕部相机画面](docs/images/lift-carton.png)](docs/images/lift-carton.png) | [![双手将内存条对准插槽，右侧显示拇指和食指的接触深度](docs/images/install-dimm-power-on.png)](docs/images/install-dimm-power-on.png) | [![机器人在键盘上打出 RevoBench!，屏幕显示输入结果](docs/images/type-text.png)](docs/images/type-text.png) |
| 同时查看头部和双腕相机画面 | 观察不同手指的接触深度 | 调整技能参数，观察机器人动作 |

## 打开环境

在已有 Isaac Sim 5.1 和 Isaac Lab 2.3.2 的 Python 3.11 环境中，进入本仓库根目录。新机器先按[首次准备 Ubuntu 环境](#首次准备-ubuntu-环境)安装。首次安装会从 GitHub 获取固定版本的 RevoSim。场景、纹理和内置策略权重都在仓库里，无需访问策略的上游仓库。

```bash
python -m pip install -e .
revobench visualize
```

查看器默认打开 `install_dimm_power_on`，仅用于交互式可视化。你可以在 GitHub Releases 下载[预渲染的任务视频](docs/TASK_VIDEOS.md)；数据录制、轨迹数据集和评测工具均不在查看器的功能范围内。全部 **76 个内置场景**均支持技能。右侧 **Scene** 下拉菜单按字母排序，也可以从命令行列出场景或指定初始场景（全部 76 个任务 ID 与截图见[任务与技能总览](docs/TASKS.zh-CN.md)）：

```bash
revobench visualize --list
revobench visualize --task cube_reorient
revobench visualize --task assembly_bench
revobench visualize --task make_burger
```

## 用鼠标控制机器人

在 **Viewport** 下方的 **Direct Control** 中，点 **L** 选左手，点 **R** 选右手，默认右手。按住任意轴或手指按钮横向拖动，向左减小、向右增大，松开后保持当前姿态。也可以点按钮左半边减小、右半边增大。

| 按钮 | 动作 | 单击步长 |
| --- | --- | --- |
| X、Y、Z | 沿世界坐标轴平移手掌基座 | 2 毫米 |
| Rx、Ry、Rz | 以手掌基座为中心，绕世界坐标轴旋转 | 1° |
| Thumb、Index、Middle、Ring、Little | 单独伸开或弯曲一根手指，联动 MCP、PIP、DIP 三个关节 | 每个关节 2° |

**Reset** 停止技能并恢复场景初始姿势。切换场景也会清除手动调整。拖动时，查看器沿路径检查机器人各连杆的网格。遇到新的自碰撞或超出可达范围时，控制条显示 **Limit**，机器人保持上一次接受的姿态。手动控制时场景物体固定，不阻挡手部运动。要让机器人实际抓取和移动物体，请使用 **Skills**。

## 任务能力分类（DTCH）

全部 76 个内置场景均按 **DTCH** 四维先验能力体系标注（每维 `1`–`4` 级），衡量稳健完成任务所需的能力门槛，不代表模型实测通过率，且**四个维度独立使用、禁止相加作为总难度分**。含多个独立物理子目标的任务同时提供分阶段明细（`Peak + Stage Profile`）。当前所有 `T` 分级均标为 `estimated`，待有/无触觉可比消融验证后方改为 `verified`。

| 维度 | 评估内容（`1` → `4` 级） | 1 级 | 2 级 | 3 级 | 4 级 | 合计 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **D · 手部灵巧性** | 固定抓型/单指按推 → 多指定姿/抗扭矩 → 同手分指异步/多物控制 → 主动换指/掌内操控 | 19 | 44 | 9 | 4 | 76 |
| **T · 触觉需求** | 视觉几何足够 → 离散确认接触/到位/限位 → 接触中连续调力/防滑/纠偏 → 主动触探隐藏属性 | 4 | 37 | 35 | 0 | 76 |
| **C · 双手协作** | 单手核心操作 → 双手独立分工 → 扶稳/共持/串行交接 → 载荷/倾角/抛接实时双向耦合 | 23 | 16 | 29 | 8 | 76 |
| **H · 时序与状态** | 单一目标 → 短程顺序流程 → ≥3 个不同目标且维护中间态/暂存约束 → 强约束规划与恢复 | 17 | 50 | 8 | 1 | 76 |

完整等级定义、四条一票否决校准规则与内置对照标尺见[**任务能力分类与 DTCH 评分规范**](docs/TASK_TAXONOMY.md)；全部 76 项的机器可读评分、阶段明细与依据见 [**configs/tasks/dtch_scores.json**](configs/tasks/dtch_scores.json)；逐项任务编码与技能说明见[**任务与技能总览**](docs/TASKS.zh-CN.md)。

## 让机器人操作物体

[![浏览全部 76 个任务的截图与技能说明](https://img.shields.io/badge/RevoBench-%E6%B5%8F%E8%A7%88%E5%85%A8%E9%83%A8%2076%20%E4%B8%AA%E4%BB%BB%E5%8A%A1%E4%B8%8E%E6%8A%80%E8%83%BD%20%E2%86%92-0A66C2?style=for-the-badge)](docs/TASKS.zh-CN.md)

在 **Viewport** 下方的 **Skills** 点击动作。需要前置操作的按钮会在上一步成功后启用，等待时保持当前姿态；支持 **Run All** / **Finish All** 的场景可一键连续完成并在步间保留物理状态。手动控制可以随时接管，**Reset** 恢复整个场景。任务失败时按提示重置后重试。

点击下方任意任务即可跳转到 [**docs/TASKS.zh-CN.md**](docs/TASKS.zh-CN.md) 查看对应截图、启动命令、技能列表与详细说明：

| 场景 | Task ID | 按钮 |
| --- | --- | --- |
| [三工位装配 · Assembly Bench](docs/TASKS.zh-CN.md#assembly_bench) | `assembly_bench` | Thread Nut、Mesh Gear、Insert Plug |
| [夹面包 · Bakery Tongs](docs/TASKS.zh-CN.md#bakery_tongs) | `bakery_tongs` | Pick Up Tongs → First Loaf → Second Loaf → Return Tongs |
| [双手沙包抛接 · Beanbag Toss](docs/TASKS.zh-CN.md#beanbag_toss) | `beanbag_toss` | Continuous Toss、Left → Right、Right → Left、Pick Up L、Pick Up R |
| [夹馒头称重 · Bun Weighing](docs/TASKS.zh-CN.md#bun_weighing) | `bun_weighing` | Target (g)（12 / 24 / 36 / 50）→ Execute、Add One、Remove One |
| [双手端铸铁锅 · Carry Dutch Oven](docs/TASKS.zh-CN.md#carry_dutch_oven) | `carry_dutch_oven` | Carry Pot |
| [拧咖啡机手柄 · Coffee Handle Turn](docs/TASKS.zh-CN.md#coffee_handle_turn) | `coffee_handle_turn` | Unlock & Relock |
| [指背翻币与双手抛接 · Coin Roll](docs/TASKS.zh-CN.md#coin_roll) | `coin_roll` | Left Hand / Right Hand + Roll Left、Roll Right、Toss to L、Toss to R |
| [大提琴前奏曲 · Concert Cello](docs/TASKS.zh-CN.md#concert_cello) | `concert_cello` | Bach · BWV 1007 |
| [音乐会竖琴卡农 · Concert Harp](docs/TASKS.zh-CN.md#concert_harp) | `concert_harp` | Play Canon in D |
| [单手魔方还原 · Cube · Single Hand](docs/TASKS.zh-CN.md#cube_reorient) | `cube_reorient` | Examples / Random 3 / Random 6 → Scramble → Solve |
| [刷杯子内侧 · Scrub Cup Interior](docs/TASKS.zh-CN.md#daily_tabletop_scrub_cup_interior) | `daily_tabletop_scrub_cup_interior` | Scrub cup interior |
| [桌面扫垃圾入簸箕 · Sweep Waste Into Dustpan](docs/TASKS.zh-CN.md#daily_tabletop_sweep_waste_into_dustpan) | `daily_tabletop_sweep_waste_into_dustpan` | Sweep into Pan |
| [双手拧开塑料瓶盖 · Unscrew Bottle Cap](docs/TASKS.zh-CN.md#daily_tabletop_unscrew_bottle_cap) | `daily_tabletop_unscrew_bottle_cap` | Unscrew bottle cap |
| [合书并整理书架 · Desk Books](docs/TASKS.zh-CN.md#desk_books) | `desk_books` | Run All / Finish All 或 Close Book → Shelve Orbit → Shelve Atlas → Shelve Alpine |
| [收纳茶具并挂杯 · Desk Cup](docs/TASKS.zh-CN.md#desk_cup) | `desk_cup` | Run All / Finish All 或 Store Scoop → Remove Lid → Hang Cup |
| [开抽屉收纳文具 · Desk Drawer](docs/TASKS.zh-CN.md#desk_drawer) | `desk_drawer` | Run All / Finish All 或 Clear Paper → Open Drawer → Store Eraser → Store Stapler → Close Drawer |
| [折眼镜并入盒 · Desk Glasses](docs/TASKS.zh-CN.md#desk_glasses) | `desk_glasses` | Run All / Finish All 或 Fold Temples → Store Glasses |
| [桌面整理并关灯 · Desk Organization](docs/TASKS.zh-CN.md#desk_organization) | `desk_organization` | Run All / Finish All 或 Paper 1 → Paper 2 → Phone → Headphones → Light Off |
| [盖笔帽并分类插笔 · Desk Pens](docs/TASKS.zh-CN.md#desk_pens) | `desk_pens` | Run All / Finish All 或 Cap & Store → Blue Pen → Amber Pen → Green Pen |
| [DJ 打碟 · DJ Turntable](docs/TASKS.zh-CN.md#dj_turntable) | `dj_turntable` | DJ Set |
| [双手骰子翻面 · Double Dice Reorient](docs/TASKS.zh-CN.md#double_dice_reorient) | `double_dice_reorient` | Left（1–6）、Right（1–6）→ Turn |
| [架子鼓摇滚律动 · Drumkit](docs/TASKS.zh-CN.md#drumkit) | `drumkit` | Rock Groove |
| [电动螺丝刀拧螺丝 · Fasten Screw](docs/TASKS.zh-CN.md#fasten_screw) | `fasten_screw` | Pick Up → Fasten → Dock |
| [文件夹收笔 · Folder Store Pen](docs/TASKS.zh-CN.md#folder_store_pen) | `folder_store_pen` | Lift Pen → Open → Store Pen → Close |
| [桌面冰箱取饮料 · Fridge Drinks](docs/TASKS.zh-CN.md#fridge_drinks) | `fridge_drinks` | Open Door → Take Orange → Take Lime → Close Door |
| [双手装水果 · Fruit Basket](docs/TASKS.zh-CN.md#fruit_basket) | `fruit_basket` | Fill Basket |
| [锤子敲钉子 · Hammer](docs/TASKS.zh-CN.md#hammer) | `hammer` | Pick Up Hammer → Drive Nail |
| [方销插入 · Insert Peg](docs/TASKS.zh-CN.md#insert_peg) | `insert_peg` | Insert Peg |
| [插笔入筒 · Insert Pen](docs/TASKS.zh-CN.md#insert_pen) | `insert_pen` | Insert Pen |
| [移液管插入容器 · Insert Pipette](docs/TASKS.zh-CN.md#insert_pipette) | `insert_pipette` | Insert Pipette |
| [安装内存条并开机 · Install DIMM Power On](docs/TASKS.zh-CN.md#install_dimm_power_on) | `install_dimm_power_on` | Install DIMM → Power On |
| [锅中取菜装碗 · Kitchen](docs/TASKS.zh-CN.md#kitchen) | `kitchen` | Serve from Wok |
| [提水桶 · Lift Bucket](docs/TASKS.zh-CN.md#lift_bucket) | `lift_bucket` | Carry Bucket |
| [双手搬纸箱 · Lift Carton](docs/TASKS.zh-CN.md#lift_carton) | `lift_carton` | Refresh Target、Move Carton |
| [提水壶盖 · Lift Kettle Lid](docs/TASKS.zh-CN.md#lift_kettle_lid) | `lift_kettle_lid` | Lift Lid → Lower Lid |
| [提锅盖 · Lift Pot Lid](docs/TASKS.zh-CN.md#lift_pot_lid) | `lift_pot_lid` | Lift Lid → Lower Lid |
| [制作汉堡 · Make Burger](docs/TASKS.zh-CN.md#make_burger) | `make_burger` | Run All / Finish All 或 Base → Patty → Cheese → Tomato → Lettuce → Top |
| [书架取书并摊开 · Open Book](docs/TASKS.zh-CN.md#open_book) | `open_book` | Take Book → Set Down → Open |
| [落地冰箱开门 · Open Fridge](docs/TASKS.zh-CN.md#open_fridge) | `open_fridge` | Open Fridge |
| [开合订书机 · Open Stapler](docs/TASKS.zh-CN.md#open_stapler) | `open_stapler` | Open → Load Strip → Close |
| [单手转笔 · Pen Spin](docs/TASKS.zh-CN.md#pen_spin) | `pen_spin` | Grasp & Start、Forward、Reverse、Stop |
| [插充电插头 · Plug Charger](docs/TASKS.zh-CN.md#plug_charger) | `plug_charger` | Plug In |
| [电钻对准作业 · Power Drill](docs/TASKS.zh-CN.md#power_drill) | `power_drill` | Pick Up Drill → Align → Put Back |
| [擦黑板 · Erase Board](docs/TASKS.zh-CN.md#proposal_05_erase_board) | `proposal_05_erase_board` | Erase board |
| [叉铲翻面包 · Turn Bread](docs/TASKS.zh-CN.md#proposal_07_turn_bread) | `proposal_07_turn_bread` | Turn bread |
| [抽出书下毛笔 · Extract Brushpen](docs/TASKS.zh-CN.md#proposal_16_extract_brushpen) | `proposal_16_extract_brushpen` | Extract brushpen |
| [异形拼块入框 · Pack Tetris](docs/TASKS.zh-CN.md#proposal_24_pack_tetris) | `proposal_24_pack_tetris` | Pack pieces |
| [试管架换位 · Reindex Tubes](docs/TASKS.zh-CN.md#proposal_27_reindex_tubes) | `proposal_27_reindex_tubes` | Swap tubes |
| [L 块过窄缝 · Extract L Piece](docs/TASKS.zh-CN.md#proposal_28_extract_l_piece) | `proposal_28_extract_l_piece` | Turn through gap |
| [抽底书稳闹钟 · Extract Bottom Book](docs/TASKS.zh-CN.md#proposal_31_bottom_book) | `proposal_31_bottom_book` | Unload and pull |
| [单手一次抓双瓶 · Two Bottles One Grasp](docs/TASKS.zh-CN.md#proposal_38_two_bottles_one_grasp) | `proposal_38_two_bottles_one_grasp` | Move both bottles |
| [棒球帽空中换握 · Hat Brim Handover](docs/TASKS.zh-CN.md#proposal_40_hat_brim) | `proposal_40_hat_brim` | Regrip and turn |
| [桌面滚球接球 · Roll and Catch](docs/TASKS.zh-CN.md#proposal_43_roll_and_catch) | `proposal_43_roll_and_catch` | Roll and catch |
| [笔记本定点盖印 · Stamp Notebook](docs/TASKS.zh-CN.md#proposal_50_stamp_notebook) | `proposal_50_stamp_notebook` | Stamp notebook |
| [铲勺协作托苹果 · Two Tools Apple](docs/TASKS.zh-CN.md#proposal_52_two_tools_apple) | `proposal_52_two_tools_apple` | Transfer apple |
| [擀面杖滚压海绵 · Roller Sponge](docs/TASKS.zh-CN.md#proposal_55_roller_sponge) | `proposal_55_roller_sponge` | Roll over sponge |
| [持盘擦拭正反面 · Wipe Plate Faces](docs/TASKS.zh-CN.md#proposal_58_wipe_plate_faces) | `proposal_58_wipe_plate_faces` | Wipe both faces |
| [水平端盘运球 · Ball Plate Level](docs/TASKS.zh-CN.md#proposal_63_ball_plate_level) | `proposal_63_ball_plate_level` | Carry the plate |
| [搭书本斜坡滚球 · Book Ramp Ball](docs/TASKS.zh-CN.md#proposal_65_book_ramp_ball) | `proposal_65_book_ramp_ball` | Build ramp and roll |
| [单手量杯逐颗倒骰子 · Meter Dice Cup](docs/TASKS.zh-CN.md#proposal_71_meter_dice_cup) | `proposal_71_meter_dice_cup` | Pour one at a time |
| [双手双杯倒球 · Cup to Cup Ball](docs/TASKS.zh-CN.md#proposal_72_cup_to_cup_ball) | `proposal_72_cup_to_cup_ball` | Pour golf ball |
| [横放罐头金字塔 · Can Pyramid](docs/TASKS.zh-CN.md#proposal_75_can_pyramid) | `proposal_75_can_pyramid` | Stack cans |
| [餐刀手柄安全交接 · Utensil Safe Handover](docs/TASKS.zh-CN.md#proposal_76_utensil_safe_handover) | `proposal_76_utensil_safe_handover` | Hand over knife safely |
| [双手稳托装柠檬平底锅 · Loaded Skillet Support](docs/TASKS.zh-CN.md#proposal_91_loaded_skillet_support) | `proposal_91_loaded_skillet_support` | Move loaded skillet |
| [抽积木叠高 · Pull Jenga Block](docs/TASKS.zh-CN.md#pull_jenga_block) | `pull_jenga_block` | Probe → Extract → Stack |
| [室内高尔夫推杆 · Putt Golf Ball](docs/TASKS.zh-CN.md#putt_golf_ball) | `putt_golf_ball` | Bimanual golf putt |
| [旋转弹簧旋钮 · Rotate Knob](docs/TASKS.zh-CN.md#rotate_knob) | `rotate_knob` | Turn Knob |
| [推拉美工刀 · Slide Utility Knife](docs/TASKS.zh-CN.md#slide_utility_knife) | `slide_utility_knife` | Extend and Retract |
| [拆解鲁班锁 · Solve Burr Puzzle](docs/TASKS.zh-CN.md#solve_burr_puzzle) | `solve_burr_puzzle` | Brace → Pull Key → Park Key → Lift Post |
| [实验室移液器按压 · SOP Lab Pipetting](docs/TASKS.zh-CN.md#sop_lab_pipetting) | `sop_lab_pipetting` | Pick Up → Press → Dock |
| [积木叠放 · Stack Blocks](docs/TASKS.zh-CN.md#stack_blocks) | `stack_blocks` | Stack Cylinder → Stack Cube |
| [单反相机换镜头 · Swap DSLR Lens](docs/TASKS.zh-CN.md#swap_dslr_lens) | `swap_dslr_lens` | Remove 50mm → Mount 85mm |
| [细绳系牛结 · Tie Cow Hitch](docs/TASKS.zh-CN.md#tie_cow_hitch) | `tie_cow_hitch` | Tie cow hitch |
| [键盘打字 · Type Text](docs/TASKS.zh-CN.md#type_text) | `type_text` | 文本框 → Type |
| [双手展长竹帘 · Unroll Bamboo Mat](docs/TASKS.zh-CN.md#unroll_bamboo_mat) | `unroll_bamboo_mat` | Unroll bamboo mat |
| [木制迷宫运钢珠 · Wooden Labyrinth](docs/TASKS.zh-CN.md#wooden_labyrinth) | `wooden_labyrinth` | Lift Board → Guide Marble → Set Down |

## 查看相机和触觉

主视图保持场景远景。标签只切换右侧面板。

- **Cameras** 同时显示头部、左腕和右腕的画面。
- **Tactile** 在同一页显示十指视触觉和双手压阻。
  - 上半区显示十指的标记位移和接触深度。点击任意格选中手指并查看峰值。黄色线段将标记位移放大 4 倍。深度色标为 0–4 毫米，峰值显示实际计算结果。稳定抓取可能主要由指根或掌心承托，因此指尖深度可以为零。Depth 和 Marker 只描述指尖胶垫。
  - 下半区并排显示双手的压阻点阵，覆盖指尖、指腹、指侧和掌面。左右手用同一比例，按张开手的标定姿态展示。青色表示无响应，响应增强时逐渐变黄、变红。
  - 直接点选感应点，或拖动 **Sample** 选择 RevoSim 采样位置（0–518）。圆环标出所选点，下方标明部位和对应的 RevoBench **MT** 通道（0–450）。将鼠标停在 **MT** 标签上，可查看左右手的通道读数、张手坐标和峰值。压阻响应经过空间扩散，可能大于 1，不能当作牛顿或帕斯卡。

**Tactile Target** 指定每只手的接触目标。RevoSim MT 压力是无量纲响应，与任务控制器使用的法向接触载荷分别显示。

查看器按当前各指节和目标的实际姿态调用 RevoSim MT 的 TacMap、HydroShear 和 WarpSDF。场景切换或首次加载触觉时可能需要短暂等待。

## 首次准备 Ubuntu 环境

参考环境为 Ubuntu 22.04 或 24.04、RTX 5090、Python 3.11、Isaac Sim 5.1 和 Isaac Lab 2.3.2。使用 Ubuntu 桌面会话和 NVIDIA 显卡。请先按 [Isaac Sim 安装指南](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) 准备好驱动，在项目根目录用以下命令安装依赖，然后按上面的步骤安装本项目。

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

查看器直接依赖的版本见 [pyproject.toml](pyproject.toml)。RevoSim 固定在 [c862db2](https://github.com/BrainCoTech/RevoSim/tree/c862db29a964422721e231533a80078181d381a5)。若只需要校验随仓库提供的文件，Python 3.11 即可，无需启动 Isaac Sim。

```bash
python tools/asset_sources.py check
```

## 许可证与资产

RevoBench 自有代码采用 [Apache-2.0](LICENSE)。第三方模型、标定、贴图与策略保留各自的条款，其中 PartNet-Mobility 有非商业使用限制。含 ManiTwin 碗模型的历史版本仍受其条款约束。使用和再分发前请查看 [NOTICE](NOTICE) 和[资产说明](docs/ASSET_CATALOG.md)，其中列出了固定版本、下载来源和待确认的授权范围。

## Release Roadmap

### 当前 · 仿真环境与交互式查看器

运行 `revobench visualize` 即可打开仿真环境。你可以用鼠标控制双臂和手指，也可以在带有内置策略的场景中点击 **Skills** 下的按钮，观看机器人自主操作。相机画面和触觉反馈都能在同一界面中实时查看。

### 下一步 · 样例数据与更多任务环境

我们会分批发布更多任务的样例数据，包括机器人的操作轨迹。同时，我们会继续调校物体的接触参数和初始布局，开放更多可用于策略微调的仿真环境。

### 后续计划 · 任务成功条件与评测数据

我们会先公布每个任务的成功条件，说明如何判定一次操作是否成功。随后发布基线策略在各项任务上的评测数据，并列出策略输入和评测设置，方便大家在相同条件下比较结果。

查看 [RevoBench 官网路线图](https://braincotech.github.io/revobench-web/#roadmap)，了解项目的最新进展。
