# RevoBench

[English](README.md) | **简体中文**

[![RevoBench 50 个任务与技能总览](https://img.shields.io/badge/RevoBench-50%20%E4%B8%AA%E4%BB%BB%E5%8A%A1%E4%B8%8E%E6%8A%80%E8%83%BD-0A66C2?style=for-the-badge)](docs/TASKS.zh-CN.md)
[![RevoBench 官网](https://img.shields.io/badge/RevoBench-%E5%AE%98%E7%BD%91-2EA44F?style=for-the-badge)](https://braincotech.github.io/revobench-web/)
[![Isaac Sim](https://img.shields.io/badge/Isaac%20Sim-5.1.0-76B900?style=for-the-badge)](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/)
[![License](https://img.shields.io/badge/License-Apache%202.0-555555?style=for-the-badge)](LICENSE)

[任务与技能总览（50 个场景）](docs/TASKS.zh-CN.md) · [五项桌面收纳完整录像](docs/TASK_VIDEOS.md#desk-skills) · [25 条 Blender 视频（1.5 倍速）](docs/TASK_VIDEOS.md#blender-25) · [RevoBench 官网](https://braincotech.github.io/revobench-web/) · [跨场景操作演示](https://braincotech.github.io/revobench-web/#scenes) · [发布路线图](#release-roadmap)

**RevoBench 是面向具身智能体的双手灵巧操作与触觉评测基准。** 在精细操作中，手指常常会挡住相机视野，让接触细节难以看清。我们希望通过 RevoBench 研究机器人如何结合视觉和触觉，协调双手，及时调整抓握姿态。

本仓库提供基于 Isaac Sim 的交互式查看器。在 Ubuntu 上运行 `revobench visualize`，就可以用鼠标控制 RevoTron 的双臂和手指，也可以让机器人执行内置技能。你可以从头部和腕部相机观察双手的动作，再切到触觉面板，查看指尖的接触位置，以及手指和掌面的压力分布如何随动作变化。

查看完整的[**任务与技能总览**](docs/TASKS.zh-CN.md)，了解全部 50 个内置场景的截图、技能按钮与使用说明；也可以在官网的[任务库](https://braincotech.github.io/revobench-web/#tasks)查看最新进展。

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

查看器默认打开 `install_dimm_power_on`，仅用于交互式可视化。你可以在 GitHub Releases 下载[预渲染的任务视频](docs/TASK_VIDEOS.md)；数据录制、轨迹数据集和评测工具均不在查看器的功能范围内。全部 **50 个内置场景**均支持技能。顶部 **Scene** 下拉菜单按字母排序，也可以从命令行列出场景或指定初始场景（全部 50 个任务 ID 与截图见[任务与技能总览](docs/TASKS.zh-CN.md)）：

```bash
revobench visualize --list
revobench visualize --task cube_reorient
revobench visualize --task assembly_bench
revobench visualize --task make_burger
```

## 用鼠标控制机器人

主视图下方的 **Direct Control** 默认选中右侧。点 **Left** 或 **Right** 切换手臂。左边的曲线显示 7 个手臂关节，右边按五指分组显示 21 个手指关节。数值单位为度，每条滑轨对应当前关节的活动范围。技能运行时，曲线会跟随仿真姿态更新。

[![RevoTron 双臂仿真，主视图下方显示手臂与五指的关节曲线，右侧显示头部和双腕相机](docs/images/direct-control.png)](docs/images/direct-control.png)

点击滑轨或上下拖动可以调整单个关节，横向划过多条滑轨可以一次调整多个关节。点关节名称，再用 **−1°** 或 **+1°** 微调。手动改变角度会接管这一侧的动作。

右侧默认显示 **Cameras**。切到 **Tactile** 可以边调关节边看触觉反馈，切到 **Pose** 可以在更高的滑轨上编辑同一侧关节。

曲线下方保留了位姿和手指按钮。按住按钮横向拖动，向左减小、向右增大，松开后保持当前姿态。也可以点按钮左半边减小、右半边增大。

| 按钮 | 动作 | 单击步长 |
| --- | --- | --- |
| X、Y、Z | 沿世界坐标轴平移手掌基座 | 2 毫米 |
| Rx、Ry、Rz | 以手掌基座为中心，绕世界坐标轴旋转 | 1° |
| Thumb、Index、Middle、Ring、Little | 单独伸开或弯曲一根手指，联动 MCP、PIP、DIP 三个关节 | 每个关节 2° |

**Reset scene** 停止技能并恢复场景初始姿势。切换场景也会清除手动调整。拖动时，查看器沿路径检查机器人各连杆的网格。遇到新的自碰撞或超出可达范围时，控制条显示 **Limit**，机器人保持上一次接受的姿态。手动控制时场景物体固定，不阻挡手部运动。要让机器人实际抓取和移动物体，请使用 **Skills**。

## 让机器人操作物体

[![浏览全部 50 个任务的截图与技能说明](https://img.shields.io/badge/RevoBench-%E6%B5%8F%E8%A7%88%E5%85%A8%E9%83%A8%2050%20%E4%B8%AA%E4%BB%BB%E5%8A%A1%E4%B8%8E%E6%8A%80%E8%83%BD%20%E2%86%92-0A66C2?style=for-the-badge)](docs/TASKS.zh-CN.md)

在右下角的 **Skills** 点击动作。需要前置操作的按钮会在上一步成功后启用，等待时保持当前姿态；支持 **Run All** / **Finish All** 的场景可一键连续完成并在步间保留物理状态。手动控制可以随时接管，**Reset scene** 恢复整个场景。任务失败时按提示重置后重试。

点击下方任意任务即可跳转到 [**docs/TASKS.zh-CN.md**](docs/TASKS.zh-CN.md) 查看对应截图、启动命令、技能列表与详细说明：

| 场景 | Task ID | 按钮 |
| --- | --- | --- |
| [三工位装配 · Assembly Bench](docs/TASKS.zh-CN.md#assembly_bench) | `assembly_bench` | Thread Nut、Mesh Gear、Insert Plug |
| [夹面包 · Bakery Tongs](docs/TASKS.zh-CN.md#bakery_tongs) | `bakery_tongs` | Pick Up Tongs → First Loaf → Second Loaf → Return Tongs |
| [双手沙包抛接 · Beanbag Toss](docs/TASKS.zh-CN.md#beanbag_toss) | `beanbag_toss` | Continuous Toss、Left → Right、Right → Left、Pick Up L / R |
| [夹馒头称重 · Bun Weighing](docs/TASKS.zh-CN.md#bun_weighing) | `bun_weighing` | Target (g) → Execute、Add One、Remove One |
| [双手端铸铁锅 · Carry Dutch Oven](docs/TASKS.zh-CN.md#carry_dutch_oven) | `carry_dutch_oven` | Carry Pot |
| [拧咖啡机手柄 · Coffee Handle Turn](docs/TASKS.zh-CN.md#coffee_handle_turn) | `coffee_handle_turn` | Turn Handle → Return Handle |
| [指背翻币与双手抛接 · Coin Roll](docs/TASKS.zh-CN.md#coin_roll) | `coin_roll` | Left/Right Hand + Roll Left、Roll Right、Toss to L、Toss to R |
| [单手魔方还原 · Cube · Single Hand](docs/TASKS.zh-CN.md#cube_reorient) | `cube_reorient` | Scramble → Solve |
| [杯子挂架 · Cup Hang](docs/TASKS.zh-CN.md#cup_hang) | `cup_hang` | Hang Cup |
| [合书并整理书架 · Desk Books](docs/TASKS.zh-CN.md#desk_books) | `desk_books` | Run All · Close Book → Shelve Orbit → Shelve Atlas → Shelve Alpine |
| [收纳茶具并挂杯 · Desk Cup](docs/TASKS.zh-CN.md#desk_cup) | `desk_cup` | Run All · Store Scoop → Remove Lid → Hang Cup |
| [开抽屉收纳文具 · Desk Drawer](docs/TASKS.zh-CN.md#desk_drawer) | `desk_drawer` | Run All · Clear Paper → Open Drawer → Store Eraser → Store Stapler → Close Drawer |
| [折眼镜并入盒 · Desk Glasses](docs/TASKS.zh-CN.md#desk_glasses) | `desk_glasses` | Run All · Fold Temples → Store Glasses |
| [桌面整理并关灯 · Desk Organization](docs/TASKS.zh-CN.md#desk_organization) | `desk_organization` | Run All · Paper 1 → Paper 2 → Phone → Headphones → Light Off |
| [盖笔帽并分类插笔 · Desk Pens](docs/TASKS.zh-CN.md#desk_pens) | `desk_pens` | Run All · Cap & Store → Blue Pen → Amber Pen → Green Pen |
| [DJ 打碟 · DJ Turntable](docs/TASKS.zh-CN.md#dj_turntable) | `dj_turntable` | DJ Set |
| [双手骰子翻面 · Double Dice Reorient](docs/TASKS.zh-CN.md#double_dice_reorient) | `double_dice_reorient` | Left、Right → Turn |
| [电动螺丝刀拧螺丝 · Fasten Screw](docs/TASKS.zh-CN.md#fasten_screw) | `fasten_screw` | Pick Up → Fasten → Dock |
| [折叠眼镜 · Fold Glasses](docs/TASKS.zh-CN.md#fold_glasses) | `fold_glasses` | Fold Temples → Lift & Place |
| [文件夹收笔 · Folder Store Pen](docs/TASKS.zh-CN.md#folder_store_pen) | `folder_store_pen` | Lift Pen → Open → Store Pen → Close |
| [桌面冰箱取饮料 · Fridge Drinks](docs/TASKS.zh-CN.md#fridge_drinks) | `fridge_drinks` | Open Door → Take Orange → Take Lime → Close Door |
| [双手装水果 · Fruit Basket](docs/TASKS.zh-CN.md#fruit_basket) | `fruit_basket` | Fill Basket |
| [锤子敲钉子 · Hammer](docs/TASKS.zh-CN.md#hammer) | `hammer` | Pick Up Hammer → Drive Nail |
| [方销插入 · Insert Peg](docs/TASKS.zh-CN.md#insert_peg) | `insert_peg` | Insert Peg |
| [插笔入筒 · Insert Pen](docs/TASKS.zh-CN.md#insert_pen) | `insert_pen` | Insert Pen |
| [移液管插入容器 · Insert Pipette](docs/TASKS.zh-CN.md#insert_pipette) | `insert_pipette` | Insert Pipette |
| [安装内存条并开机 · Install DIMM Power On](docs/TASKS.zh-CN.md#install_dimm_power_on) | `install_dimm_power_on` | Install DIMM → Power On |
| [锅中取菜装碗 · Kitchen](docs/TASKS.zh-CN.md#kitchen) | `kitchen` | Move Potato → Move Meat 1 → Move Meat 2 |
| [提水桶 · Lift Bucket](docs/TASKS.zh-CN.md#lift_bucket) | `lift_bucket` | Carry Bucket |
| [双手搬纸箱 · Lift Carton](docs/TASKS.zh-CN.md#lift_carton) | `lift_carton` | Refresh Target、Move Carton |
| [提水壶盖 · Lift Kettle Lid](docs/TASKS.zh-CN.md#lift_kettle_lid) | `lift_kettle_lid` | Lift Lid → Lower Lid |
| [提锅盖 · Lift Pot Lid](docs/TASKS.zh-CN.md#lift_pot_lid) | `lift_pot_lid` | Lift Lid → Lower Lid |
| [制作汉堡 · Make Burger](docs/TASKS.zh-CN.md#make_burger) | `make_burger` | Run All · Base → Patty → Cheese → Tomato → Lettuce → Top |
| [盖笔帽并收纳 · Marker Capping](docs/TASKS.zh-CN.md#marker_capping) | `marker_capping` | Cap & Store |
| [书架取书并摊开 · Open Book](docs/TASKS.zh-CN.md#open_book) | `open_book` | Take Book → Set Down → Open |
| [落地冰箱开门 · Open Fridge](docs/TASKS.zh-CN.md#open_fridge) | `open_fridge` | Open Fridge |
| [开合订书机 · Open Stapler](docs/TASKS.zh-CN.md#open_stapler) | `open_stapler` | Open → Close |
| [单手转笔 · Pen Spin](docs/TASKS.zh-CN.md#pen_spin) | `pen_spin` | Grasp & Start、Forward、Reverse、Stop |
| [插充电插头 · Plug Charger](docs/TASKS.zh-CN.md#plug_charger) | `plug_charger` | Plug In |
| [电钻对准作业 · Power Drill](docs/TASKS.zh-CN.md#power_drill) | `power_drill` | Pick Up Drill → Align → Put Back |
| [精准称重 · Precision Weighing](docs/TASKS.zh-CN.md#precision_weighing) | `precision_weighing` | Target (g) → Execute |
| [抽积木叠高 · Pull Jenga Block](docs/TASKS.zh-CN.md#pull_jenga_block) | `pull_jenga_block` | Probe → Extract → Stack |
| [Real2Sim 桌面整理 · Real2Sim Desk Tidy](docs/TASKS.zh-CN.md#real2sim_desk_tidy) | `real2sim_desk_tidy` | Clear Paper → Dock Phone → Hang Headphones |
| [旋转弹簧旋钮 · Rotate Knob](docs/TASKS.zh-CN.md#rotate_knob) | `rotate_knob` | Turn Knob |
| [拆解鲁班锁 · Solve Burr Puzzle](docs/TASKS.zh-CN.md#solve_burr_puzzle) | `solve_burr_puzzle` | Brace → Pull Key → Park Key → Lift Post |
| [实验室移液器按压 · SOP Lab Pipetting](docs/TASKS.zh-CN.md#sop_lab_pipetting) | `sop_lab_pipetting` | Pick Up → Press → Dock |
| [积木叠放 · Stack Blocks](docs/TASKS.zh-CN.md#stack_blocks) | `stack_blocks` | Stack Cube → Add Cylinder |
| [单反相机换镜头 · Swap DSLR Lens](docs/TASKS.zh-CN.md#swap_dslr_lens) | `swap_dslr_lens` | Remove 50mm → Mount 85mm |
| [键盘打字 · Type Text](docs/TASKS.zh-CN.md#type_text) | `type_text` | 文本框 → Type |
| [木制迷宫运钢珠 · Wooden Labyrinth](docs/TASKS.zh-CN.md#wooden_labyrinth) | `wooden_labyrinth` | Lift Board → Guide Marble → Set Down |

## 查看相机和触觉

点顶部的 **Overview** 查看全景，点 **Detail** 拉近观察操作区域。切换右侧标签会保留主视图的视角。点 **Kit tools** 可以重新显示 Isaac Sim 菜单和工具栏。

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

RevoBench 自有代码采用 [Apache-2.0](LICENSE)。第三方模型、标定、贴图与策略保留各自的条款，其中 PartNet-Mobility 和 ManiTwin 有非商业使用限制。使用和再分发前请查看 [NOTICE](NOTICE) 和[资产说明](docs/ASSET_CATALOG.md)，其中列出了固定版本、下载来源和待确认的授权范围。

## Release Roadmap

### 当前 · 仿真环境与交互式查看器

运行 `revobench visualize` 即可打开仿真环境。你可以用鼠标控制双臂和手指，也可以在带有内置策略的场景中点击 **Skills** 下的按钮，观看机器人自主操作。相机画面和触觉反馈都能在同一界面中实时查看。

### 下一步 · 样例数据与更多任务环境

我们会分批发布更多任务的样例数据，包括机器人的操作轨迹。同时，我们会继续调校物体的接触参数和初始布局，开放更多可用于策略微调的仿真环境。

### 后续计划 · 任务成功条件与评测数据

我们会先公布每个任务的成功条件，说明如何判定一次操作是否成功。随后发布基线策略在各项任务上的评测数据，并列出策略输入和评测设置，方便大家在相同条件下比较结果。

查看 [RevoBench 官网路线图](https://braincotech.github.io/revobench-web/#roadmap)，了解项目的最新进展。
