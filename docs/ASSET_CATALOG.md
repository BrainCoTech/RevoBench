# 场景、策略与许可

[v37 清单](../configs/assets/v37.json) 按包内相对路径和 SHA-256 固定 647 个文件，包括 101 个场景、309 个模型及配套文件、209 张独立纹理、20 个策略与指令文件和 8 份上游声明。模型目录含 293 个 USDC 图层、4 个 USD 源图层、扫描素材、来源说明和编译后的沙包模型。[来源清单](../configs/assets/source_catalog.json) 记录版本、文件哈希、已知许可与恢复方法。另见 [NOTICE](../NOTICE) 和 [项目许可证](../LICENSE)。

## 当前版本与历史清单

相较 [v36](../configs/assets/v36.json)，v37 新增 25 个桌面任务，共 103 个文件。每项各有一个场景和三个 USDC 图层，分别保存显示模型、物理模型和 60 Hz 关节指令。嵌套杯与汉诺塔共新增三张纹理。原有 76 个场景及其配套资产的文件哈希均未改变。

[任务目录](TASKS.zh-CN.md) 中的任务 ID 对应 `scenes/<id>.usda`、`models/<id>.usdc`、`models/<id>_physics.usdc` 和 `models/<id>_motion.usdc`。恢复时请保留这些相对路径和共用纹理。运行 `python tools/asset_sources.py check --usd` 可核对文件与引用。新增任务的上游资产再分发许可尚未核实，逐项状态见来源清单中的 `license` 字段。

### v36 与更早版本

相较 [v35](../configs/assets/v35.json)，v36 新增 6 个原生 480 Hz PhysX 双手灵巧操作与乐器演奏场景（39 个资产文件：6 份场景 `.usda`、13 份模型 `.usdc`、20 张项目自制纹理），所有既有 v35 资产哈希保持不变：

- **三项桌面与落地拓展任务**：`putt_golf_ball`（落地室内推杆果岭、68 棱柱圆杯、铝制推杆与双直拇指扁平握柄）、`unroll_bamboo_mat`（42 片被动铰链长竹帘，需两段物理推展）与 `tie_cow_hitch`（10 mm 60 节被动 D6 关节双色编织绳、黄铜环木架及双精度运动表）。
- **三项乐器演奏任务**：`drumkit`（自由 6-DoF 双鼓槌与军鼓/落地桶鼓/Crash/Ride 四件套被动打击物理）、`concert_harp`（32 弦 64 刚体 96 被动关节音乐会竖琴，演奏《D 大调卡农》）与 `concert_cello`（被动 2-DoF 尾针 4/4 大提琴与自由 6-DoF 琴弓，演奏巴赫 BWV 1007 前奏曲）。三项乐器任务均自带由 480 Hz 实测接触/离弦/运弓物理事件驱动的离线音频合成模块（`*_audio.py`），采用 Apache-2.0 许可，不含第三方音库文件。

以下保留 v35 相对 v34 的变更记录：

相较 [v34](../configs/assets/v34.json)，v35 新增 80 个路径，更新 128 个同名文件，移除 35 个路径。其中，杯子的原始贴图移至源 USD 指定的 `025_mug/textures/`，显示层也引用同一文件。杯子、美工刀和黑板的构建输入仍随包提供。13 个旧物件模型和仅供它们使用的 9 张纹理已经移除。

挂杯、叠眼镜和盖笔帽分别并入 [茶具](TASKS.zh-CN.md#desk_cup)、[眼镜](TASKS.zh-CN.md#desk_glasses)和[文具](TASKS.zh-CN.md#desk_pens)任务。`precision_weighing` 已下线。请用 v37 的源码或 wheel 恢复当前场景及其控制器。下文提到的[旧清单](../configs/assets/)及其构建环境仅用于复现对应的历史版本。

- [厨房](../tools/build_kitchen.py)使用项目生成的炒锅、锅铲、碗及五块食材。[咖啡机](../tools/build_coffee_handle_turn.py)、[壶盖](../tools/build_lift_kettle_lid.py)和[订书机](../tools/build_open_stapler.py)分别提供可拆卸滤柄、带定位键的自由盖和可装入的钉条。
- [实验台](../tools/build_pipetting.py)包含玻璃移液管插入和手持移液器按压两套器具。[灵巧操作道具](../tools/build_dexterity_props.py)包含键盘、硬币、沙包和转笔的显示表面。装配参数、硬币续接指令及双骰配置的当前哈希见来源清单中的 `skill_calibrations_v35`。
- [木积木](../tools/build_stack_blocks.py)、[文件夹](../tools/build_folder_store_pen.py)、[电批](../tools/build_fasten_screw.py)和[插笔架](../tools/build_insert_pen.py)使用任务专属模型。部分对象沿用旧名称以匹配触觉目标。

## v33 新增的 25 项桌面灵巧操作（Tabletop）

v33 新增 25 个桌面双手灵巧操作场景（146 个资产文件：25 份场景 `.usda`、75 份模型与溯源依赖、46 张贴图），复用原有 RevoTron、摄影棚与工作台及共享碰撞配置 [tabletop_revotron_physics.usdc](../src/revobench/models/tabletop_revotron_physics.usdc)。每个场景均为独立的显示层与 PhysX 刚体物理层，无隐形辅助件、无物体运动学锁死。

- **日常与工具操作**：`slide_utility_knife`、`daily_tabletop_scrub_cup_interior`、`daily_tabletop_sweep_waste_into_dustpan`、`daily_tabletop_unscrew_bottle_cap`、`proposal_05_erase_board`、`proposal_07_turn_bread`、`proposal_50_stamp_notebook`、`proposal_52_two_tools_apple`、`proposal_55_roller_sponge`、`proposal_58_wipe_plate_faces`、`proposal_76_utensil_safe_handover`。
- **受限取物、几何装配与多物握持**：`proposal_16_extract_brushpen`、`proposal_24_pack_tetris`、`proposal_27_reindex_tubes`、`proposal_28_extract_l_piece`、`proposal_31_bottom_book`、`proposal_38_two_bottles_one_grasp`、`proposal_40_hat_brim`、`proposal_75_can_pyramid`。
- **动态引导、倾倒计量与承重协同**：`proposal_43_roll_and_catch`、`proposal_63_ball_plate_level`、`proposal_65_book_ramp_ball`、`proposal_71_meter_dice_cup`、`proposal_72_cup_to_cup_ball`、`proposal_91_loaded_skillet_support`。
- **溯源说明**：随包提供的来源说明包括 `daily_tabletop_scrub_cup_interior`（Bench2Dex `025_mug`）的 [PROVENANCE.md](../src/revobench/models/scrub_cup_source/PROVENANCE.md) 和 `proposal_05_erase_board`（Bench2Dex `219_mini-chalkboard`、`217_whiteboard-eraser`）的 [PROVENANCE.md](../src/revobench/models/erase_board_source/PROVENANCE.md)。`slide_utility_knife` 的 DexVerse 来源版本和原始文件 SHA-256 见[构建脚本](../tools/build_slide_utility_knife.py)，[来源清单](../configs/assets/source_catalog.json) 记录了原始资产目录及用于校验哈希的 [v33 清单](../configs/assets/v33.json)。

从 v37 源码或 wheel 恢复全部文件，保持 `revobench/` 相对路径不变。各场景的构建脚本位于 `tools/build_*.py`，可使用 `python tools/asset_sources.py check --usd` 校验全部文件与 USD 引用，并在 Ubuntu Isaac Sim 环境中用 `python tests/run_tabletop_kit.py` 运行全量 Kit 回归检查。

## 桌面整理与收纳

六个场景按物品分开，每个场景有独立的显示层和物理层。各场景的动作顺序见[技能表](../README.zh-CN.md#让机器人操作物体)。

- [工作桌](../src/revobench/scenes/desk_organization.usda)复用 Real2Sim 桌面，在灯泡上加发光材质和光源。左手食指压下弹簧开关超过 4 毫米并产生接触力时关灯，松手后按键回弹。
- [书架](../src/revobench/scenes/desk_books.usda)沿用 Open Book 的被动书脊和低书架，增加两本带插图的独立精装书。[文具](../src/revobench/scenes/desk_pens.usda)包括记号笔、中空笔帽、三支散笔和分色收纳架。
- [抽屉](../src/revobench/scenes/desk_drawer.usda)复用纸团扫描件，配有木质柜体与收纳桶。抽屉沿被动滑轨移动 180 毫米，橡皮和订书机分别占用一个隔间。订书机作为单个刚体参与收纳。
- [眼镜](../src/revobench/scenes/desk_glasses.usda)保留原有两侧铰链，浅盒入口有 5° 斜面。[茶具](../src/revobench/scenes/desk_cup.usda)增加茶勺、可取下的杯盖和分格托盘。眼镜、杯子和杯架沿用 DexVerse 的资产与许可，见 [NOTICE](../NOTICE)。

保留相对路径，从 v37 清单对应的源码或 wheel 恢复全部依赖。重建桌面物体时需保留 Open Book 等基础模型。不同版本的 OpenUSD 可能产生不同的二进制编码。

```bash
for task in organization books pens drawer glasses cup; do
    python "tools/build_desk_${task}.py"
done
python tools/asset_sources.py check --usd
```

## 桌面冰箱取饮料

[桌面冰箱](../src/revobench/scenes/fridge_drinks.usda)和两瓶饮料由项目自制，复用已有的机器人、摄影棚和桌面。箱体固定，带把手的门绕被动铰链转动。两瓶饮料各重 245 克，是独立的密封刚体。瓶身图案由网格颜色绘制，温度显示为装饰。可从 v30 源码或 wheel 恢复，或用 usd-core 24.5 和 NumPy 1.26.0 运行 `python tools/build_fridge_drinks.py` 重建模型，再用 `python tools/asset_sources.py check --usd` 校验。

## 制作汉堡与取书

[制作汉堡](../src/revobench/scenes/make_burger.usda)使用六个独立的食材刚体和七只浅盘。食材的显示网格保留了芝麻、菜叶褶皱和烤痕，碰撞计算使用平底凸包。[取书](../src/revobench/scenes/open_book.usda)使用低书架和一本精装书。书脊是被动铰链，书的上下两半可摊平。封面和内页插图由几何图形绘制。

两个场景都由项目自制，最早随 v29 分发，当前版本随 v37 源码和 wheel 提供，复用已有的机器人、摄影棚和桌面。使用 usd-core 24.5 和 NumPy 1.26.0 分别运行 `python tools/build_make_burger.py` 和 `python tools/build_open_book.py` 可重建显示与物理模型。用 `python tools/asset_sources.py check --usd` 校验文件和引用。

## 三工位装配

[装配板](../src/revobench/scenes/assembly_bench.usda)使用 RevoBench 自制的 `scene.assembly.v1` 几何，工位类型参考 [Applied Intuition 的研究文章](https://www.appliedintuition.com/research-blog/primitive-simulation-models-for-contact-rich-rl)。原始几何和工位布局由[来源清单](../configs/assets/source_catalog.json)中的 `assembly_bench_v1` 固定。装配板固定在桌面，螺母、60 齿、40 齿、20 齿齿轮和插头分别为 72、160、85、28 和 42 克的自由刚体。v35 的装配板与工件共有 738 个碰撞形状，包括导程为 4 毫米的内外螺纹，另有 6 个桌面碰撞形状。装配板与工件的接触偏移量为 0.1 毫米，静止偏移量为零，静摩擦和动摩擦系数均取原场景的滑动摩擦系数 1.0。

装配技能使用 [v2 参数](../src/revobench/policies/assembly_bench/parameters_v2.json)。五个搓转控制点共用一个腕姿，按六角螺母相对两面与指腹法向拟合。拇指和食指分别依据 MT 实测值微调闭合量。齿轮抓取时为无名指和小指留出桌面间隙。[原版参数](../src/revobench/policies/assembly_bench/parameters.json) 随旧版本保留。文件只含动作参数，不含示范视频和已保存的物理状态。

从 v37 源码或对应 wheel 恢复 `scenes/assembly_bench.usda`、`models/assembly_bench.usdc` 和 `models/assembly_bench_physics.usdc`，同时保留随包的机器人、摄影棚与桌面。若已准备原始 RevoBench 工件及 `configs/assets/assembly_v1_manifest.json`，可在安装 usd-core 24.5 后执行 `python tools/build_assembly_bench.py REVOBENCH_SOURCE` 重建两份模型，再执行 `python tools/asset_sources.py check --usd`。

## 双手装水果与开冰箱门

[双手装水果](../src/revobench/scenes/fruit_basket.usda)复用空间场景 v5 中 Kuutti Siitonen 的 [Wicker Basket 01](https://polyhaven.com/a/wicker_basket_01)（CC0）。保留藤篮的原始网格和漫反射贴图，为 350 克的篮子加入底板和四片斜壁。苹果、柠檬、青柠、橘子和梨取自 [NVIDIA SimReady 固定版本](https://huggingface.co/datasets/nvidia/simready-assets/tree/9eadae061bf3f6fcee629b3286d5593c05415b42)，按 [CC BY 4.0](../src/revobench/notices/SimReady.LICENSE) 使用。保留原尺寸，调整网格原点和梨的朝向，缩小贴图并转为 JPEG，按各自网格构建凸包碰撞体。

[开冰箱门](../src/revobench/scenes/open_fridge.usda)使用 [3D Assets 的落地双门冰箱](https://3dassets.dev/assets/home-appliances-and-utility-fridge-freezer-open-door-28760d2f)（CC0，[14039 v1 原始 GLB](https://cdn.3dassets.dev/assets/14039/v1/model.glb)）。转换时将预先打开的上门转回关闭位置，镜像为右铰链，去掉挡住内腔的外壳前面，重装显示屏并添加内衬与固定陈列物。上门含把手和门架，合计 7.6 千克，铰链带阻尼，限位 0° 至 106°。柜体和冷冻门固定。场景中移除了桌面及其碰撞体。

从 v26 对应源码或 0.29.0 wheel 恢复两个场景的 `scenes/`、`models/`、`textures/` 和 `notices/` 文件，保留目录结构。重建模型使用 usd-core 24.5、NumPy 1.26.4、SciPy 1.15.3、Pillow 11.3.0。[来源清单](../configs/assets/source_catalog.json)列出下载地址、文件名和 SHA-256。将 NVIDIA 文件按原目录放在 `INPUT` 下，藤篮 USD 与纹理分别放入 `INPUT/wicker_basket_01/` 和其 `textures/` 子目录。再运行以下命令。

```bash
python tools/build_fruit_basket.py INPUT
python tools/build_open_fridge.py INPUT/model.glb
python tools/asset_sources.py check --usd
```

## 盖笔帽并收纳

盖笔帽并收纳已并入[文具整理](TASKS.zh-CN.md#desk_pens)。历史场景沿用 RevoTron、工作台及 Insert Pen 的双指捏取姿势。双手盖笔帽的动作参考 [DexTutor 的实机演示](https://dextutor.github.io/#real)，之后加入将笔收入笔筒的步骤。22 克记号笔、6 克中空笔盖和 248 克笔筒均为项目自制的自由刚体，按 Apache-2.0 提供。盖腔与筒壁用分段凸包保留开口。演示视频和第三方模型未打包。

如需复现独立任务，从 v25 对应源码或 0.28.0 wheel 恢复 `scenes/marker_capping.usda`、`models/marker_capping.usdc` 和 `models/marker_capping_physics.usdc`。保留配套工作台和相对路径。用 usd-core 24.5 运行[构建脚本](../tools/build_marker_capping.py)可重建两个模型。运行 `python tools/asset_sources.py check --usd` 校验。

## 夹面包

[夹面包场景](../src/revobench/scenes/bakery_tongs.usda)复用现有 RevoTron、工作台和移液器的右手起始姿态。项目自制面包夹、夹架、木板、取餐托盘和两条 38 克刚体面包，适用 Apache-2.0。两条夹臂各重 57 克，尾部用一个带扭簧的转动关节连接。手指直接捏合夹臂。面包碰撞体采用凸包，割纹和芝麻仅用于显示。

从 v37 源码或 wheel 恢复 `scenes/bakery_tongs.usda`、`models/bakery_tongs.usdc` 和 `models/bakery_tongs_physics.usdc`，保留配套工作台和相对路径。使用 usd-core 24.5 运行[构建脚本](../tools/build_bakery_tongs.py)可重建两个模型。运行 `python tools/asset_sources.py check --usd` 校验。

## 夹馒头称重

[夹馒头称重场景](../src/revobench/scenes/bun_weighing.usda)复用 RevoTron、工作台和移液器的右手握姿，按秤盘去皮后的弹簧位移计算净重。项目自制平板秤、托盘、四个刚体馒头、支架和带回弹铰链的手持夹，适用 Apache-2.0。夹子的两条夹臂各有一个转动关节，拇指推杆的直线行程为 10 毫米。秤面由刚度 120 N/m 的弹簧支撑。

从 v37 源码或 wheel 配套恢复 `scenes/bun_weighing.usda`、`models/bun_weighing.usdc` 和 `models/bun_weighing_physics.usdc`。使用 usd-core 24.5 运行[构建脚本](../tools/build_bun_weighing.py)可以重新生成两个模型。运行 `python tools/asset_sources.py check --usd` 校验文件和引用。[执行与判定](TASKS.zh-CN.md#bun_weighing)

## 双手沙包抛接

[沙包场景](../src/revobench/scenes/beanbag_toss.usda)和共用的 [DAgger 学生](../src/revobench/policies/beanbag_toss/student.npz)由 RevoBench 制作，适用 Apache-2.0。MuJoCo 3.17.0 模型包含 80 克、半径 36 毫米的自由刚体沙包，使用 [brainco-description 的 d93f418 版本](https://github.com/BrainCoTech/brainco-description/tree/d93f418a5d915bd4a976cfc7c42b6ec2424ae023)的 189 个碰撞网格。原有 CAD 和标定条款继续适用。训练教师可用物体几何信息。学生使用头部 RGB 与双手各六个法向载荷，保留自身输出历史。RevoSim 触觉供界面查看。

v27 从 0.21.0 的提交 `2985d07` 恢复原始 `student.npz` 和输入编码，权重与 [v20](../configs/assets/v20.json) 的哈希一致。场景与动力学保持不变。前一版使用 MT 压力输入的学生可从 v26 和对应的 0.29.0 运行代码恢复。

从 v37 源码或 wheel 恢复 `scenes/beanbag_toss.usda`、`models/beanbag_toss.usdc`、`models/beanbag_toss.mjb.xz` 和 `policies/beanbag_toss/student.npz`，保留包内路径和对应运行代码。运行 `python tools/asset_sources.py check --usd` 验证文件和引用。

## 物理交互

v35 的电批由右手食指压下开关，检查批头与螺钉的啮合、转角和进给是否同步。下列两段记录旧版物理模型的来源。

v16 为 `fasten_screw`、`fold_glasses`、`folder_store_pen`、`real2sim_desk_tidy`、`solve_burr_puzzle`、`sop_lab_pipetting`、`swap_dslr_lens` 和 `wooden_labyrinth` 增加独立的物理模型。眼镜和文件夹取自 DexVerse，保留被动铰链。桌面物件、锁条、镜头和钢珠按刚体接触运动。空载工具保留弹簧按钮，当时的电动螺丝刀由拇指触发，螺丝沿轴的位移根据实测转角和 6 毫米螺距计算。

v14 为 `cup_hang`、`hammer`、`insert_peg`、`insert_pipette`、`lift_bucket`、`power_drill` 和 `pull_jenga_block` 增加碰撞与关节模型。请配套恢复同一版本的 `scenes/<任务>.usda` 和 `models/<任务>_physics.usdc`。这七个场景使用包内几何和控制器实时仿真，无需下载轨迹。移液管和玻璃容器已固定到加工文件的 SHA-256，更早的来源及再分发许可仍待确认。

在已安装本版本的 Ubuntu Isaac Sim 环境中运行 `python tests/run_skills.py`，可依次执行上面两批中仍在使用的场景动作，检查关节目标范围、显示层更新和各步骤的物理结果。

## 安装与恢复

从本版本源码或 wheel 安装即可得到下表所列的全部场景和推理文件。无需下载原始素材、示范或训练数据。Isaac Sim 和 Isaac Lab 按 [README](../README.zh-CN.md#首次准备-ubuntu-环境) 安装，RevoSim 由包管理器按提交安装。各场景通过相对路径引用 `models/studio.usdc`、机器人、工作台和纹理。

若当前检出的是对应版本的源码，可用第一条命令从当前提交恢复缺失的策略文件。第二条命令会比对完整文件列表与 SHA-256。请先保留需要的本地改动。

```bash
git restore --source=HEAD -- src/revobench/policies/cube_reorient/teacher.pt
python tools/asset_sources.py check
```

发布前可在独立目录安装 OpenUSD 进行额外校验，避免改变 Isaac Sim 自带的 USD 版本。检查递归覆盖场景、显示层、物理层、动作层和上游 USD 源文件，允许 Isaac Sim 的五种内置 MDL 引用，其余引用均需在包内解析。

```bash
python3.11 -m venv build/usd-check
build/usd-check/bin/python -m pip install usd-core==24.5
build/usd-check/bin/python tools/asset_sources.py check --usd
```

## 指背翻币与双手抛接

[硬币场景](../src/revobench/scenes/coin_roll.usda) 复用工作台的双臂、MT 手和三路相机。硬币直径 32 mm、厚 2.4 mm、质量 10 g，触觉目标为 `coin`。金蓝两面和币边共用一张闭合显示网格。

翻币和抛接共用[同一物理层](../src/revobench/models/coin_roll_physics.usdc)。它引用原有 RevoTron 模型，加入 48 边凸包硬币。为防止薄币沉入表面，该层将 MCP、PIP 碰撞体的负静止偏移设为零。机器人几何、关节增益和其他场景保持原样。

[四个起步文件](../src/revobench/policies/coin_physx)含初始关节角和硬币初始位姿。[八个续接文件](../src/revobench/policies/coin_chain)仅含每秒 60 帧的绝对关节目标角（弧度）、实验组和运行编号。文件名末尾的两个方向始终表示起手和第一次翻币方向。指令按机器人左手、右手排列，每侧依次为 7 个臂关节和 21 个手关节，顺序见 [joint_names](../src/revobench/physics.py)。

- `coin_physx_roll_20261219_01` 和 `coin_chain_roll_20261219_01`（G1V1T1）分别提供四种起步和两种接币后的翻币轨迹。参考小米机器人视频中的换指顺序和翻面时机。四指依次或逆序承托，硬币翻面三次，最后一指独立承托至少 0.25 秒。
- `coin_chain_toss_20261219_01`（G1V0T1）提供四种首次抛接和两种回抛，均未使用示范。硬币从食指或小指背起抛，连续无接触飞行至少 0.20 秒，对侧手指接稳至少 0.25 秒。两组均使用几何先验和仿真法向接触力，后者与 MT 的 451 路压力读数含义不同。

从 v37 源码或 wheel 配套恢复上述场景、机器人、物理层和十二份指令。Isaac Sim 5.1.0 的 PhysX 以 480 Hz 连续求解，换段时只切换关节指令。固定起点指令对引擎和平台敏感。在安装了本版本的 Ubuntu Isaac Sim 环境中运行 `python tests/run_coin_skills.py`，检查四条路线、两个往返、衔接处状态和失去支撑时的自由落体。独立抛接版本可从提交 `6eed79e` 按 v17 清单恢复，旧版固定腕模型及指令可从提交 `08ace0d` 按 v16 清单恢复。

## 随包推理权重

| 场景与文件 | 固定版本 | 随包 SHA-256 |
| --- | --- | --- |
| [单手魔方 teacher.pt](../src/revobench/policies/cube_reorient/teacher.pt) | [Cube Reorient v8.8-best-20261026](https://github.com/KeZhang19/cube-reorient/releases/tag/v8.8-best-20261026)，`f14e4f7`，第 9999 次迭代 | `84c243398f04bd8621a4526109dcc48e29e99bac0291370d768fed8771683da2` |
| [转笔 policy_v40.onnx](../src/revobench/policies/pen_spin/policy_v40.onnx) | [PenSpin v4.0](https://github.com/tannjieee/revo3-penspin/tree/089c28ab45affd4f3c55d4b6572a079e3775f58c/checkpoints/supermimic_v4_primitives)，`089c28a` | `3c1b19fcb6758d31777c0e3017e724c7d10024e3c625fea706f7876b87f3aa44` |
| [转笔 config_v40.json](../src/revobench/policies/pen_spin/config_v40.json) | 与 ONNX 同版本，移除训练机路径，保留修改说明 | `0f6c121c37a64d5d1cc064055f1fddfc96354605342d12c9fa1e3e64ec77d055` |
| [双骰 policy.onnx](../src/revobench/policies/double_dice_reorient/policy.onnx) | RevoBench v34，左右手共用的手指策略 | `008b31bb77648cd3efc83b6db7b77281e6b454dfa276ea45473115e57bae12f6` |
| [双骰 config.json](../src/revobench/policies/double_dice_reorient/config.json) | 与 ONNX 配套的关节顺序、控制时序及反馈参数 | `3b2fac97fa56fc8c8ff58920e201fdc9e341fb26e699e739e4ed71565f64a428` |

双骰策略在 Isaac Sim 5.1.0 PhysX 中用交叉熵法搜索手指动作，根据动作扰动拟合倾角纠偏增益，再导出为 ONNX。[控制器](../src/revobench/dice.py)将两手的目标点数、动作阶段和实测朝向误差组成一批，以 30 Hz 输出每手 21 个手指关节的目标角。项目自制的策略和配置适用 Apache-2.0，骰子模型和贴图的授权说明见下表。从 v37 源码或 wheel 配套恢复 `policies/double_dice_reorient/` 下的两个文件。在 Isaac Sim 环境运行 `python tests/run_dice.py` 可检查全部 36 种点数组合。

魔方和转笔策略的上游链接用于溯源，可能需要权限。魔方版仅保留与原件逐项一致的 16 个 actor 张量、动作定义和迭代号。转笔 ONNX 与上游相同。保留 [Cube Reorient](../src/revobench/notices/cube-reorient.LICENSE) 和 [PenSpin](../src/revobench/notices/revo3-penspin.LICENSE) 仓库的 Apache-2.0 声明。魔方发布说明未单列权重许可，对外分发前仍需确认权重授权。魔方规划器 [kociemba 1.2.1](https://pypi.org/project/kociemba/1.2.1/) 为单独安装的 GPL-2.0 依赖。

## 其他上游资产

下列固定链接供查阅原件。原件与转换后的 USD 文件哈希不同，不能直接覆盖包内模型。

| 来源 | 文件、处理和授权范围 |
| --- | --- |
| RevoBench | 自制布局、夹具、打字和 DJ 台按项目许可提供。组合工作台和整机 CAD 中的外部素材需另行确认。 |
| [BrainCo 机器人描述 da56832](https://github.com/BrainCoTech/brainco-description/tree/da568324b86b74538dd1e08479103faa90dd9647) | 关节和网格来自固定版本。与 [e85cf1f](https://github.com/BrainCoTech/brainco-description/blob/e85cf1f7bb593551fca5152f4241b59edcda6b59/LICENSE) 相同的网格附带 [Apache-2.0 声明](../src/revobench/notices/brainco-description.LICENSE)。两个版本的 URDF 不同。 |
| RevoSim [外观 99581e7](https://github.com/BrainCoTech/RevoSim/tree/99581e7ddbe7526815f16c180ef6f8a116987735) 与 [触觉 c862db2](https://github.com/BrainCoTech/RevoSim/tree/c862db29a964422721e231533a80078181d381a5) | [MIT 声明](../src/revobench/notices/RevoSim.LICENSE)和[上游说明](../src/revobench/notices/RevoSim-c862db2.THIRD_PARTY_NOTICES.md)。银色外观、CAD 和标定保留原授权边界，仍需核对再分发范围。 |
| [DexVerse b10435d](https://huggingface.co/datasets/dexverse/DexVerse_release/tree/b10435dc3483862d4de76711bf2343319456c751/assets) | [核心资产](https://huggingface.co/datasets/dexverse/DexVerse_release/resolve/b10435dc3483862d4de76711bf2343319456c751/assets/core_assets.zip) 与 [厨房补充](https://huggingface.co/datasets/dexverse/DexVerse_release/resolve/b10435dc3483862d4de76711bf2343319456c751/assets/long_horizon_extra.zip)。数据卡标注 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，须同时遵守每项原始资产条款。清单记录了 33 个已核对的源图层。 |
| [PartNet-Mobility 条款](https://sapien.ucsd.edu/about) | `lift_bucket` 100431 和 `lift_pot_lid` 100015。旧版壶盖与旋钮的来源分别为 101305 和 100866。仅供非商业研究与教学，提供访问前需对方同意条款。公开分发前须单独处理。 |
| [ManiTwin-100K](https://huggingface.co/datasets/ManiTwin/ManiTwin-100K) | v34 及更早版本的 `kitchen` 使用 [cereal_bowl/000 原件](https://huggingface.co/datasets/ManiTwin/ManiTwin-100K/resolve/525bc931c201988806a17fe3b5f96646a00de6ff/ManiTwin-100K/cereal_bowl/000/base_rescaled.usdz)，转成显示和碰撞几何。数据卡标注 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。 |
| [YCB](https://www.ycbbenchmarks.com/object-models/) | `hammer` 的 048 和 `power_drill` 的 035 经 DexVerse 转换。原始模型与合成物件的再分发范围需核对。 |
| [双骰子 1029de3](https://github.com/KeZhang19/reorent-double-objects/tree/1029de3530a0250dd62d01fb3ee7d75d85b3f8c7) | 两颗骰子沿用网格与贴图，上游访问受限，未找到模型单独的再分发许可。 |
| [三阶魔方 bfd39af](https://github.com/kevinzakka/mujoco_cube/tree/bfd39af77043a3d9e44898c7db4288882a11ea72) | 小块几何、惯量和贴图转换为 USD，保留 [Apache-2.0 声明](../src/revobench/notices/cube.LICENSE)。 |

## 显示、物理与传感器

`lift_pot_lid` 的锅身和锅盖均为六自由度刚体，锅盖可脱离锅沿，在桌面独立停稳后再被抓起。显示模型保留可见的玻璃弧顶，物理层为盖面、边缘和提手提供碰撞几何。请从 v37 源码或 wheel 配套恢复 `scenes/lift_pot_lid.usda`、`models/partnet_kitchen_pot.usdc`、`models/lift_pot_lid_physics.usdc` 及其相对路径引用的资产。

手动控制使用来源清单中固定版本的 RevoTron USD 关节轴、安装角和限位。查看器从当前场景的连杆变换恢复关节角，用七轴逆运动学调整手掌基座。手指从伸直到各关节的弯曲上限，保持当前的指间张角和拇指对掌姿态。临时姿态只写入内存中的 USD 图层，场景文件保持原样。

除沙包抛接使用 MuJoCo 求解接触外，技能使用米制、Z 轴朝上的独立 PhysX 场景。多数技能组合相应的 RevoTron 物理层与当前任务的物体层。机器人保留关节轴、限位、惯量和碰撞网格，手指使用 80/8 增益，手臂刚度为 600、600、600、450、450、300、300，阻尼为 30。按名称映射双臂和双手共 56 个关节，以 60 Hz 更新目标角，按 480 Hz 计算物理。触觉面板使用显示层中同步的实测姿态。

物理仿真开启同侧手臂与躯干、双臂之间以及不同手指之间的物理碰撞。关节安装处保留局部过滤。单手魔方通过 `revotron_cube_physics.usdc` 引用同一机器人，细分掌壳的凸碰撞体以保留拇指活动空间，并缩小指节间允许的压入量。指腹仍使用原来的柔性接触材料。手动拖动时，查看器按平移最多 3 毫米、旋转最多 1° 的间隔检查机器人自身的三角网格。

| 物理模型 | 处理方式 |
| --- | --- |
| 单手魔方 | 保留 57 毫米、68.5 克的魔方和贴图，含六个中心转轴和二十个棱角球关节。内部导轨力矩作用在小块和核心上，方向相反 |
| 双骰子 | 两颗边长 28 毫米、各重 25 克的自由骰子从掌心朝上、双 1 朝上的托握姿态开始，手指在掌内翻转骰子 |
| 打字工作台和 DJ 台 | 保留 61 个弹簧按键、唱片转轴及鼓垫等可动部件。按键行程决定屏幕文字 |
| 咖啡机和锅盖 | 咖啡机滤把通过三个卡耳与冲煮头啮合，可整体取下再装回。锅盖自由移动，显示与触觉表面跟随锅身和锅盖的实测位姿 |
| 装内存与开机 | 机箱、26 克自由内存条、滑动按键和转子保留独立碰撞及关节。灯带由按键行程与食指接触共同触发 |
| 搬纸箱、叠积木和厨房 | 保留桌面、箱体、积木、锅、食材和碗的碰撞几何。纸箱的目标区只供观察，无碰撞。落点与偏航在运行时生成 |
| 壶盖、订书机和旋钮 | 壶盖需在桌面停稳后对准键槽装回。订书机盖绕后铰链转动，钉条独立运动。旋钮松手后弹簧回正 |
| 双耳锅、插笔和插头 | 锅、笔和笔筒使用包内几何，插头和插座按原碰撞体尺寸生成。保持局部相对路径，恢复时需与显示模型一同检出 |

各项准备过程和原件哈希见来源清单。控制器按需加载随包策略和指令。未打包增广样本、录制轨迹或试验报告。

`pen_spin` 的默认双臂、手指和笔对齐到原策略的托笔姿势。仅启动转笔技能时加载 `models/pen_spin_physics.usdc`。右腕固定在场景姿势，21 个手指关节采用 80/8 增益，保留 MT 接触偏移和五个柔性指尖。笔长 238 毫米，直径 10 毫米，质量 13 克，使用原有三个凸包和惯量。PhysX 以 480 Hz 模拟右手与自由笔的接触，关节指令以 60 Hz 更新，策略以 50 Hz 推理。只把测得的位姿写入显示层。其余机器人部位和工作台不参与这段局部仿真。

查看器使用 [RevoSim MT 的固定版本](https://github.com/BrainCoTech/RevoSim/tree/c862db29a964422721e231533a80078181d381a5)。将十个胶面与场景中的对应网格对齐，补偿两侧中指的局部原点偏移。TacMap 计算接触深度，HydroShear 计算标记位移。

压阻计算使用 RevoSim MT 的整手布局。每手 519 个采样位置包括指尖 115 个、指腹和指侧 333 个、掌面 71 个。WarpSDF 按当前 16 个部位的位姿变换 `points_local_m`，逐部位做空间扩散。点的颜色显示各采样位置的响应。同一编号下的子采样点等权合并，得到 RevoBench 每手 451 个 MT 通道，其中手指 380 个、手掌 71 个。

面板通过 RevoSim 张手参考模型将 `centers_local_m` 变换到同一手部坐标系，以相同比例正投影到 YZ 平面，+Y 向右、+Z 向上。指侧有些点在正投影下很近，可用 **Sample** 滑块逐点选择。旧版未使用的独立标定层已移除。模型中没有采集图像或触觉读数。
