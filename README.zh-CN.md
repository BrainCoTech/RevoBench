# RevoBench

[English](README.md) | **简体中文**

[RevoBench 官网](https://braincotech.github.io/revobench-web/) · [跨场景操作演示](https://braincotech.github.io/revobench-web/#scenes) · [25 条任务视频（1.5 倍速）](docs/TASK_VIDEOS.md) · [发布路线图](#release-roadmap)

**RevoBench 是面向具身智能体的双手灵巧操作与触觉评测基准。** 在精细操作中，手指常常会挡住相机视野，让接触细节难以看清。我们希望通过 RevoBench 研究机器人如何结合视觉和触觉，协调双手，及时调整抓握姿态。

本仓库提供基于 Isaac Sim 的交互式查看器。在 Ubuntu 上运行 `revobench visualize`，就可以用鼠标控制 RevoTron 的双臂和手指，也可以让机器人执行内置技能。你可以从头部和腕部相机观察双手的动作，再切到触觉面板，查看指尖的接触位置，以及手指和掌面的压力分布如何随动作变化。

我们会持续补充新的任务场景和操作技能。欢迎在官网的[任务库](https://braincotech.github.io/revobench-web/#tasks)查看最新进展。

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

查看器用于交互式可视化。你可以在 GitHub Releases 下载[预渲染的任务视频](docs/TASK_VIDEOS.md)。数据录制、轨迹数据集和评测工具均不在查看器的功能范围内。

默认场景为 `install_dimm_power_on`。当前所有内置场景都支持技能。右侧 **Scene** 下拉菜单按字母排序，也可以从命令行列出场景或指定初始场景。

```bash
revobench visualize --list
revobench visualize --task cube_reorient
revobench visualize --task pen_spin
```

## 用鼠标控制机器人

在 **Viewport** 下方的 **Direct Control** 中，点 **L** 选左手，点 **R** 选右手，默认右手。按住任意轴或手指按钮横向拖动，向左减小、向右增大，松开后保持当前姿态。也可以点按钮左半边减小、右半边增大。

| 按钮 | 动作 | 单击步长 |
| --- | --- | --- |
| X、Y、Z | 沿世界坐标轴平移手掌基座 | 2 毫米 |
| Rx、Ry、Rz | 以手掌基座为中心，绕世界坐标轴旋转 | 1° |
| Thumb、Index、Middle、Ring、Little | 单独伸开或弯曲一根手指，联动 MCP、PIP、DIP 三个关节 | 每个关节 2° |

**Reset** 停止技能并恢复场景初始姿势。切换场景也会清除手动调整。拖动时，查看器沿路径检查机器人各连杆的网格。遇到新的自碰撞或超出可达范围时，控制条显示 **Limit**，机器人保持上一次接受的姿态。手动控制时场景物体固定，不阻挡手部运动。要让机器人实际抓取和移动物体，请使用 **Skills**。

## 让机器人操作物体

在 **Viewport** 下方的 **Skills** 点击动作。需要前置操作的按钮会在上一步成功后启用，等待时保持当前姿态。手动控制可以接管，**Reset** 恢复整个场景。任务失败时按提示重置后重试。

| 场景 | 按钮 | 动作 |
| --- | --- | --- |
| Cube · Single Hand | Scramble → Solve | 右手在掌中翻转魔方、逐层还原，双臂自然移动 |
| Double Dice Reorient | Left、Right → Turn | 分别指定两颗骰子的朝上点数，双手转动后检查实际朝向 |
| Type Text | 文本框 → Type | 双手按键，在场景里的显示器上逐字输出 |
| Coffee Handle Turn | Turn Handle → Return Handle | 右手夹住咖啡机手柄，转动约 30°，再转回并松手 |
| DJ Turntable | DJ Set | 左手来回搓动唱片，右手在四个鼓垫上打拍子 |
| Lift Pot Lid | Lift Lid → Lower Lid | 右手提起锅盖，再放回锅上 |
| Install DIMM Power On | Install DIMM → Power On | 双手取出内存条、对槽压入并松手。确认坐稳后，右食指按下电源键，灯带点亮、风扇启动 |
| Lift Carton | Refresh Target、Move Carton | 刷新目标位置和朝向，双手合抱搬运 |
| Stack Blocks | Stack Cube → Add Cylinder | 先叠方块，再把圆柱放到上层 |
| Pull Jenga Block | Probe → Extract → Stack | 右手食指试探并推出松动的积木，左手将它抽出，竖放到塔顶 |
| Hammer | Pick Up Hammer → Drive Nail | 握住锤柄抬起锤子，对准后把钉子敲入木块 |
| Fasten Screw | Pick Up → Fasten → Dock | 取出电动螺丝刀，按下开关拧紧螺丝，再把工具放回支架 |
| Fold Glasses | Fold Temples → Lift & Place | 两根食指合拢镜腿，双手夹起镜框再放回桌面 |
| Folder Store Pen | Lift Pen → Open → Store Pen → Close | 右手夹起笔，左手打开文件夹，放入笔后合上封面 |
| Real2Sim Desk Tidy | Clear Paper → Dock Phone → Hang Headphones | 把两个纸团放入桶中，将手机放上充电座，再把耳机挂到支架上 |
| Solve Burr Puzzle | Brace → Pull Key → Park Key → Lift Post | 稳住框架，抽出横向锁条放进托槽，再提起竖直锁柱放入方孔。当前演示拆解，不含重新组装 |
| SOP Lab Pipetting | Pick Up → Press → Dock | 拿起空载工具，按压并松开弹簧按钮，再放回支架。仅演示机械动作 |
| Swap DSLR Lens | Remove 50mm → Mount 85mm | 左手扶稳相机，右手旋下 50 mm 镜头放入托座，再装入并旋紧 85 mm 镜头 |
| Wooden Labyrinth | Lift Board → Guide Marble → Set Down | 双手托起迷宫，倾斜木板引导钢珠到达终点，再放回桌面 |
| Power Drill | Pick Up Drill → Align → Put Back | 拿起电钻，钻头朝下对准木板悬停，再将电钻放回桌上并松手 |
| Cup Hang | Hang Cup | 拿起杯子，将杯口套到杯架的支杆上，确认杯架承重后松手 |
| Lift Bucket | Carry Bucket | 提起活动提手，搬动水桶，放稳后松手 |
| Insert Peg | Insert Peg | 夹起方销，转腕 90° 后对准方孔插入 |
| Insert Pipette | Insert Pipette | 从支架夹起移液管，转到竖直方向，插入玻璃容器并保持夹持 |
| Kitchen | Move Potato → Move Meat 1 → Move Meat 2 | 从锅里依次取出土豆和两块肉，放进碗里 |
| Lift Kettle Lid | Lift Lid → Lower Lid | 提起壶盖，再放下、松手 |
| Open Stapler | Open → Close | 打开订书机，再合上 |
| Carry Dutch Oven | Carry Pot | 双手握住把手，把锅移到右前方 |
| Rotate Knob | Turn Knob | 转动旋钮后松手，让弹簧回位 |
| Plug Charger | Plug In | 左手夹起插头，对准插孔插入后松手 |
| Insert Pen | Insert Pen | 夹起笔，转腕放进笔筒 |
| Pen Spin | Grasp & Start、Forward、Reverse、Stop | 右手起转、换向和制动 |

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

RevoBench 自有代码采用 [Apache-2.0](LICENSE)。第三方模型、标定、贴图与策略保留各自的条款，其中 PartNet-Mobility 和 ManiTwin 有非商业使用限制。使用和再分发前请查看 [NOTICE](NOTICE) 和[资产说明](docs/ASSET_CATALOG.md)，其中列出了固定版本、下载来源和待确认的授权范围。

## Release Roadmap

### 当前 · 仿真环境与交互式查看器

运行 `revobench visualize` 即可打开仿真环境。你可以用鼠标控制双臂和手指，也可以在带有内置策略的场景中点击 **Skills** 下的按钮，观看机器人自主操作。相机画面和触觉反馈都能在同一界面中实时查看。

### 下一步 · 样例数据与更多任务环境

我们会分批发布更多任务的样例数据，包括机器人的操作轨迹。同时，我们会继续调校物体的接触参数和初始布局，开放更多可用于策略微调的仿真环境。

### 后续计划 · 任务成功条件与评测数据

我们会先公布每个任务的成功条件，说明如何判定一次操作是否成功。随后发布基线策略在各项任务上的评测数据，并列出策略输入和评测设置，方便大家在相同条件下比较结果。

查看 [RevoBench 官网路线图](https://braincotech.github.io/revobench-web/#roadmap)，了解项目的最新进展。
