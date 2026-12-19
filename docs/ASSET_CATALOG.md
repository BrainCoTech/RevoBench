# 场景、策略与许可

[v17 清单](../configs/assets/v17.json) 固定了全部 239 个随包文件，含 32 个场景、114 个模型、83 张纹理、3 个策略文件和 7 份上游声明。保留 [v12 清单](../configs/assets/v12.json)供旧版本校验。[来源清单](../configs/assets/source_catalog.json) 分别记录取得方式、上游、修订、许可、加工和恢复方法。软件本身的 [Apache-2.0](../LICENSE) 与各项上游条款的适用范围见 [NOTICE](../NOTICE)。

## 物理交互

v17 为 `fasten_screw`、`fold_glasses`、`folder_store_pen`、`real2sim_desk_tidy`、`solve_burr_puzzle`、`sop_lab_pipetting`、`swap_dslr_lens` 和 `wooden_labyrinth` 增加独立的物理模型。眼镜和文件夹取自 DexVerse，保留被动铰链。桌面物件、锁条、镜头和钢珠按刚体接触运动。空载工具保留弹簧按钮，电动螺丝刀由拇指触发，螺丝沿轴的位移根据实测转角和 6 毫米螺距计算。

本次更新也为 `cup_hang`、`hammer`、`insert_peg`、`insert_pipette`、`lift_bucket`、`power_drill` 和 `pull_jenga_block` 增加碰撞与关节模型。请配套恢复同一版本的 `scenes/<任务>.usda` 和 `models/<任务>_physics.usdc`。这七个场景使用包内几何和控制器实时仿真，无需下载轨迹。移液管和玻璃容器已固定到加工文件的 SHA-256，更早的来源及再分发许可仍待确认。

在已安装本版本的 Ubuntu Isaac Sim 环境中运行 `python tests/run_skills.py`，可依次执行上面两批场景的所有动作，检查关节目标范围、显示层更新和各步骤的物理结果。

## 安装与恢复

从本版本源码或 wheel 安装即可得到下表所列的全部场景和推理文件。无需下载原始素材、示范或训练数据。Isaac Sim 和 Isaac Lab 按 [README](../README.zh-CN.md#首次准备-ubuntu-环境) 安装，RevoSim 由包管理器按提交安装。各场景通过相对路径引用 `models/studio.usdc`、机器人、工作台和纹理。

在 Git 工作区若要恢复缺失文件，可以执行第一条命令。第二条命令会比对完整文件列表与 SHA-256。若文件有意修改，请先保留本地改动。

```bash
git restore --source=v0.15.0 -- src/revobench/policies/cube_reorient/teacher.pt
python tools/asset_sources.py check
```

发布前可在独立目录安装 OpenUSD 进行额外校验，避免改变 Isaac Sim 自带的 USD 版本。检查覆盖场景、物理模型及非活动原型，允许 Isaac Sim 的四种内置 MDL 引用，其余引用均需在包内解析。

```bash
python3.11 -m venv /tmp/revobench-usd-check
/tmp/revobench-usd-check/bin/python -m pip install usd-core==24.5
/tmp/revobench-usd-check/bin/python tools/asset_sources.py check --usd
```

## 随包推理权重

| 场景与文件 | 固定版本 | 随包 SHA-256 |
| --- | --- | --- |
| [单手魔方 teacher.pt](../src/revobench/policies/cube_reorient/teacher.pt) | [Cube Reorient v8.8-best-20261026](https://github.com/KeZhang19/cube-reorient/releases/tag/v8.8-best-20261026)，`f14e4f7`，第 9999 次迭代 | `84c243398f04bd8621a4526109dcc48e29e99bac0291370d768fed8771683da2` |
| [转笔 policy_v40.onnx](../src/revobench/policies/pen_spin/policy_v40.onnx) | [PenSpin v4.0](https://github.com/tannjieee/revo3-penspin/tree/089c28ab45affd4f3c55d4b6572a079e3775f58c/checkpoints/supermimic_v4_primitives)，`089c28a` | `3c1b19fcb6758d31777c0e3017e724c7d10024e3c625fea706f7876b87f3aa44` |
| [转笔 config_v40.json](../src/revobench/policies/pen_spin/config_v40.json) | 与 ONNX 同版本，移除训练机路径，保留修改说明 | `0f6c121c37a64d5d1cc064055f1fddfc96354605342d12c9fa1e3e64ec77d055` |

两个策略的上游链接用于溯源，可能需要权限。魔方版仅保留与原件逐项一致的 16 个 actor 张量、动作定义和迭代号。转笔 ONNX 与上游相同。保留 [Cube Reorient](../src/revobench/notices/cube-reorient.LICENSE) 和 [PenSpin](../src/revobench/notices/revo3-penspin.LICENSE) 仓库的 Apache-2.0 声明。魔方发布说明未单列权重许可，对外分发前仍需确认权重授权。魔方规划器 [kociemba 1.2.1](https://pypi.org/project/kociemba/1.2.1/) 为单独安装的 GPL-2.0 依赖。

## 其他上游资产

下列固定链接供查阅原件。原件与转换后的 USD 文件哈希不同，不能直接覆盖包内模型。

| 来源 | 文件、处理和授权范围 |
| --- | --- |
| RevoBench | 自制布局、夹具、打字和 DJ 台按项目许可提供。组合工作台和整机 CAD 中的外部素材需另行确认。 |
| [BrainCo 机器人描述 da56832](https://github.com/BrainCoTech/brainco-description/tree/da568324b86b74538dd1e08479103faa90dd9647) | 关节和网格来自固定版本。与 [e85cf1f](https://github.com/BrainCoTech/brainco-description/blob/e85cf1f7bb593551fca5152f4241b59edcda6b59/LICENSE) 相同的网格附带 [Apache-2.0 声明](../src/revobench/notices/brainco-description.LICENSE)。两个版本的 URDF 不同。 |
| RevoSim [外观 99581e7](https://github.com/BrainCoTech/RevoSim/tree/99581e7ddbe7526815f16c180ef6f8a116987735) 与 [触觉 c862db2](https://github.com/BrainCoTech/RevoSim/tree/c862db29a964422721e231533a80078181d381a5) | [MIT 声明](../src/revobench/notices/RevoSim.LICENSE)和[上游说明](../src/revobench/notices/RevoSim-c862db2.THIRD_PARTY_NOTICES.md)。银色外观、CAD 和标定保留原授权边界，仍需核对再分发范围。 |
| [DexVerse b10435d](https://huggingface.co/datasets/dexverse/DexVerse_release/tree/b10435dc3483862d4de76711bf2343319456c751/assets) | [核心资产](https://huggingface.co/datasets/dexverse/DexVerse_release/resolve/b10435dc3483862d4de76711bf2343319456c751/assets/core_assets.zip) 与 [厨房补充](https://huggingface.co/datasets/dexverse/DexVerse_release/resolve/b10435dc3483862d4de76711bf2343319456c751/assets/long_horizon_extra.zip)。数据卡标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，须同时遵守每项原始资产条款。清单记录了 33 个已核对的源图层。 |
| [PartNet-Mobility 条款](https://sapien.ucsd.edu/about) | `lift_bucket` 100431、`lift_kettle_lid` 101305、`lift_pot_lid` 100015、`rotate_knob` 100866。仅供非商业研究与教学，提供访问前需对方同意条款。公开分发前须单独处理。 |
| [ManiTwin-100K](https://huggingface.co/datasets/ManiTwin/ManiTwin-100K) | `kitchen` 使用 [cereal_bowl/000 原件](https://huggingface.co/datasets/ManiTwin/ManiTwin-100K/resolve/525bc931c201988806a17fe3b5f96646a00de6ff/ManiTwin-100K/cereal_bowl/000/base_rescaled.usdz)，转成显示和碰撞几何。数据卡标注 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。 |
| [YCB](https://www.ycbbenchmarks.com/object-models/) | `hammer` 的 048 和 `power_drill` 的 035 经 DexVerse 转换。原始模型与合成物件的再分发范围需核对。 |
| [双骰子 1029de3](https://github.com/KeZhang19/reorent-double-objects/tree/1029de3530a0250dd62d01fb3ee7d75d85b3f8c7) | 两颗骰子沿用网格与贴图，上游访问受限，未找到模型单独的再分发许可。 |
| [三阶魔方 bfd39af](https://github.com/kevinzakka/mujoco_cube/tree/bfd39af77043a3d9e44898c7db4288882a11ea72) | 小块几何、惯量和贴图转换为 USD，保留 [Apache-2.0 声明](../src/revobench/notices/cube.LICENSE)。 |

## 显示、物理与传感器

锅盖物理层移除了两个未使用的外观原型，保留碰撞原型、刚体和滑动关节。纹理由显示层从本地相对路径加载。

手动控制使用来源清单中固定版本的 RevoTron USD 关节轴、安装角和限位。查看器从当前场景的连杆变换恢复关节角，用七轴逆运动学调整手掌基座。手指从伸直到各关节的弯曲上限，保持当前的指间张角和拇指对掌姿态。临时姿态只写入内存中的 USD 图层，场景文件保持原样。

启动对应技能时，查看器在米制、Z 轴朝上的独立 PhysX 场景中组合 `models/revotron_physics.usdc` 和当前任务的物体层。机器人保留关节轴、限位、惯量和碰撞网格，手指使用 80/8 增益，手臂刚度为 600、600、600、450、450、300、300，阻尼为 30。按名称映射双臂和双手共 56 个关节，以 60 Hz 更新目标角，按 480 Hz 计算物理。触觉面板使用显示层中同步的实测姿态。

物理仿真开启同侧手臂与躯干、双臂之间以及不同手指之间的物理碰撞。关节安装处保留局部过滤。单手魔方通过 `revotron_cube_physics.usdc` 引用同一机器人，细分掌壳的凸碰撞体以保留拇指活动空间，并缩小指节间允许的压入量。指腹仍使用原来的柔性接触材料。手动拖动时，查看器按平移最多 3 毫米、旋转最多 1° 的间隔检查机器人自身的三角网格。

| 物理模型 | 处理方式 |
| --- | --- |
| 单手魔方 | 保留 57 毫米、68.5 克的魔方和贴图，含六个中心转轴和二十个棱角球关节。内部导轨力矩作用在小块和核心上，方向相反 |
| 双骰子 | 两颗边长 28 毫米、各重 25 克的自由骰子从左右手的三指夹持姿态开始 |
| 打字工作台和 DJ 台 | 保留 61 个弹簧按键、唱片转轴及鼓垫等可动部件。按键行程决定屏幕文字 |
| 咖啡机和锅盖 | 保留手柄铰链及锅盖滑动关节。按实测角度和位移同步显示与触觉表面 |
| 装内存与开机 | 机箱、26 克自由内存条、滑动按键和转子保留独立碰撞及关节。灯带由按键行程与食指接触共同触发 |
| 搬纸箱、叠积木和厨房 | 保留桌面、箱体、积木、锅、食材和碗的碰撞几何。纸箱的目标区只供观察，无碰撞。落点与偏航在运行时生成 |
| 壶盖、订书机和旋钮 | 保留滑动或旋转关节，分别同步活动部件的位姿 |
| 双耳锅、插笔和插头 | 锅、笔和笔筒使用包内几何，插头和插座按原碰撞体尺寸生成。保持局部相对路径，恢复时需与显示模型一同检出 |

各项准备过程和原件哈希见来源清单。控制器只含抓取姿态、几何参数和计算逻辑。未打包增广样本、录制轨迹或试验报告。

`pen_spin` 的默认双臂、手指和笔对齐到原策略的托笔姿势。仅启动转笔技能时加载 `models/pen_spin_physics.usdc`。右腕固定在场景姿势，21 个手指关节采用 80/8 增益，保留 MT 接触偏移和五个柔性指尖。笔长 238 毫米，直径 10 毫米，质量 13 克，使用原有三个凸包和惯量。PhysX 以 480 Hz 模拟右手与自由笔的接触，关节指令以 60 Hz 更新，策略以 50 Hz 推理。只把测得的位姿写入显示层。其余机器人部位和工作台不参与这段局部仿真。

查看器使用 [RevoSim MT 的固定版本](https://github.com/BrainCoTech/RevoSim/tree/c862db29a964422721e231533a80078181d381a5)。将十个胶面与场景中的对应网格对齐，补偿两侧中指的局部原点偏移。TacMap 计算接触深度，HydroShear 计算标记位移。

压阻计算使用 RevoSim MT 的整手布局。每手 519 个采样位置包括指尖 115 个、指腹和指侧 333 个、掌面 71 个。WarpSDF 按当前 16 个部位的位姿变换 `points_local_m`，逐部位做空间扩散。点的颜色显示各采样位置的响应。同一编号下的子采样点等权合并，得到 RevoBench 每手 451 个 MT 通道，其中手指 380 个、手掌 71 个。

面板通过 RevoSim 张手参考模型将 `centers_local_m` 变换到同一手部坐标系，以相同比例正投影到 YZ 平面，+Y 向右、+Z 向上。指侧有些点在正投影下很近，可用 **Sample** 滑块逐点选择。旧版未使用的独立标定层已移除。模型中没有采集图像或触觉读数。
