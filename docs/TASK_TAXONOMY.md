# Task Taxonomy & DTCH Rubric · 任务能力分类与 DTCH 评分规范

[Task catalog](TASKS.md) · [中文任务目录](TASKS.zh-CN.md) · [Scores / 评分数据](../configs/tasks/dtch_scores.json) · [Contributing / 贡献指南](../CONTRIBUTING.md)

**Version 1.0** · DTCH rates **prior task capability requirements** for robust execution. It does not measure empirical model pass rates. Read `D3-T2-C3-H1` as four independent requirements. In [Slide Utility Knife](TASKS.md#slide_utility_knife), fingers hold the housing while the thumb moves the slider (D3), two travel limits matter (T2), the other hand braces the housing (C3), and one out-and-back cycle completes the task (H1). **Never add the four levels into a difficulty score.**

**版本 1.0** · DTCH 评估稳健完成任务所需的**先验能力要求**，不衡量模型的实测通过率。以[推拉美工刀](TASKS.zh-CN.md#slide_utility_knife)的 `D3-T2-C3-H1` 为例。右手握壳时拇指独立推拉（D3），确认伸出和回收限位（T2），左手稳住刀壳（C3），一次往返完成目标（H1）。四个维度独立使用，**禁止相加作为总难度分**。

## Levels · 四维等级

| Level / 等级 | D · Dexterity / 手部灵巧性 | T · Tactile demand / 触觉需求 | C · Coordination / 双手协作 | H · Horizon / 时序与状态 |
| ---: | --- | --- | --- | --- |
| 1 | Fixed grip or single-finger push.<br>固定抓型或单指按推。 | Visible geometry suffices.<br>视觉与几何信息足够。 | One hand can perform the core skill.<br>单手完成核心操作。 | One functional goal, possibly repeated.<br>单一目标，可重复执行。 |
| 2 | Multi-finger enclosure, torque resistance or three-point stabilization.<br>多指包络、抗扭矩或至少三指稳定定姿。 | Detect contact, seating, release or a stop.<br>离散确认接触、到位、释放或限位。 | Separate jobs for the two hands.<br>双手各自承担相对独立的操作。 | Short linked routine or prescribed sequence.<br>短程衔接流程或有顺序约束的序列。 |
| 3 | Fingers on one hand have distinct roles or control separate objects.<br>同手分指异步操作，或分区控制多个物体。 | Continuously regulate load, resistance, slip or alignment in contact.<br>接触中根据受力、阻力或滑移连续调力、纠偏。 | Share a load, brace and operate, or pass control between hands.<br>共持、一稳一动或串行交接。 | At least three distinct required stages plus a state or temporary placement to preserve.<br>至少三个具有不同操作目标的必经阶段，且须维护中间态或暂存约束。 |
| 4 | Active finger reconfiguration or controlled in-hand motion relative to the palm.<br>主动换指或控制物体相对掌心运动。 | Actively probe a visually hidden property and use the result to decide what to do.<br>必须主动触探视觉不可辨识的属性，并据此改变决策。 | Real-time, bidirectional coupling of forces, tilt or launch and catch timing.<br>两手在载荷、倾角或抛接时机上实时双向耦合。 | Plan over constrained states, reversible moves or long-range recovery.<br>强状态空间约束、可逆规划或长程诊断恢复。 |

**Evidence for T.** The catalog contains 96 entries marked `estimated` and five marked `verified`. For the five Keep25 entries (gear assembly, nested cups, desktop assembly, loaded tray and Hanoi), the supplied verification covers 480 Hz physics, RevoSim contact traces and counterexamples. This checks the recorded interaction. Establishing that tactile input is necessary requires comparable runs with and without that input. The package does not include such an ablation for these entries.

**T 的证据。** 96 项标为 `estimated`，5 项标为 `verified`。后者是齿轮装配、嵌套杯分离、台式机装配、托盘搬运和汉诺塔。五项沿用来源记录中的验收状态，检查范围包括 480 Hz 物理仿真、RevoSim 触觉轨迹和反例。判定触觉输入是否必要，还需要可比的有触觉和无触觉对照。本次发布未附这五项的此类对照结果。

## Four mandatory calibration rules · 四条一票否决规则

Reject a rating if it violates any rule below. 任一项违反以下规则，必须退回重评。

1. **D — Check the grasp.** Use D1 when a parallel jaw or one fingertip suffices, even with tight tolerances. Ignore three-pad checks that only guard against shortcuts on light vertical picks (`insert_peg`, `proposal_27_reindex_tubes`), and count the fixed flat-hand clamp in `desk_books` as D1. D2 requires sustained multi-finger stabilization or torque resistance. D3 requires distinct finger roles on one hand or simultaneous control of separate free bodies with that hand (`proposal_38_two_bottles_one_grasp`). Reserve D4 for active finger reconfiguration or controlled object motion relative to the palm. A passive gravity pivot in a fixed two-pad pinch (`desk_pens`) stays D1.<br>
   **D 看抓型。** 平行夹爪或单指能完成就评 D1，精度要求不加级。轻物竖直起抓时，仅用于防止取巧的三指接触检查不加级（`insert_peg`、`proposal_27_reindex_tubes`），`desk_books` 的双手固定平夹也评 D1。D2 需要多指持续定姿或抗扭矩，D3 要求同手分指承担不同操作，或同手同时控制多个独立自由刚体（`proposal_38_two_bottles_one_grasp`）。D4 仅限主动换指或主动控制物体相对手掌的运动。固定两指捏持时靠重力摆正的 `desk_pens` 仍为 D1。
2. **T — Identify the feedback loop.** Rate the physical contact feedback a robust policy needs, regardless of whether the reference script runs open-loop. Discrete contact, seating, stop or release checks and constant-grip carries are T2 (`proposal_38_two_bottles_one_grasp`). Use T3 when sliding, pivoting, scrubbing or pouring requires continuous regulation of contact load, friction, slip, tilt or alignment ([Rotate Knob](../src/revobench/knob.py), `fasten_screw`, `proposal_07_turn_bread`, `proposal_58_wipe_plate_faces`). T4 requires probing a hidden property to make a decision. [Jenga](../src/revobench/jenga.py) stays T3 because its default [scene](../src/revobench/scenes/pull_jenga_block.usda) fixes the loose block at `b_3_1`. Optional slot and seed overrides are outside this rating.<br>
   **T 看反馈。** 按稳健策略所需的物理接触反馈闭环评分，参考脚本是否开环不影响分级。离散确认接触、到位、限位或释放，以及恒定握力搬运（`proposal_38_two_bottles_one_grasp`）评 T2。滑动、翻转、刷洗或倾倒时，若须在接触中连续调节载荷、摩擦、滑移、倾角或对准状态，评 T3（`rotate_knob`、`fasten_screw`、`proposal_07_turn_bread`、`proposal_58_wipe_plate_faces`）。T4 要求主动探明隐藏属性后才能决策。抽积木默认场景的松块固定在 `b_3_1`，仍评 T3。通过接口另选槽位或指定随机种子的配置不在本次评分范围内。
3. **C — Trace both roles.** Ignore incidental help. Independent jobs are C2, including sequential work on a stably supported object without a direct handoff or shared load (`proposal_71_meter_dice_cup`, `desk_drawer`). Quasi-static bracing, shared rigid carries and sequential handovers are C3. Reserve C4 for real-time coupling of opposing forces or tilts on a free object, even with partial support from a plate or table (`proposal_07_turn_bread`), or coupled launch and catch timing (`beanbag_toss`).<br>
   **C 看双手关系。** 顺手协助不提升 C1。独立分工评 C2，包括两手先后操作稳定承托的物体、既无直接交接也不共同承重的情形（`proposal_71_meter_dice_cup`、`desk_drawer`）。准静态扶稳、共搬刚体或串行交接评 C3。只有双手实时耦合地施加对向力、共同调节自由物体的倾角或配合抛接时机（`beanbag_toss`），才评 C4。`proposal_07_turn_bread` 翻面时即使盘面分担部分载荷，叉铲仍须实时配合。
4. **H — Trace dependencies.** Repetition alone never raises H. The routine of closing a book and shelving three volumes uses two distinct subgoals. Linear acquire → use → return routines and independent tidying or sorting sequences stay H2. H3 requires at least three distinct stages plus either a temporary placement to undo later (retrieve the buffered tube in `proposal_27_reindex_tubes`) or an uninterrupted airborne hold or active mechanical constraint across different operations. In `swap_dslr_lens`, keep the camera braced while parking the old lens and mounting its replacement. In `proposal_58_wipe_plate_faces`, keep the dish airborne through wiping, inversion and wiping the other face. Reserve H4 for constrained planning or recovery.<br>
   **H 看依赖。** 重复本身不升级。合书后连续上架三本仍是两类子目标。取用 → 操作 → 归还的线性工具流程，以及独立整理或分类序列，均评 H2。H3 至少要有三个操作目标不同的必经阶段，还须在后续取回暂存物或撤销暂存安排（`proposal_27_reindex_tubes`），或跨不同操作持续悬持物体或维持主动机械约束。`swap_dslr_lens` 在停放旧镜头、安装新镜头期间要持续扶稳机身，`proposal_58_wipe_plate_faces` 从擦内侧、翻盘到擦底面都要保持盘子悬空。H4 留给强约束规划或长程恢复。

## Public anchors · 内置任务对照标尺

| Level / 等级 | D | T | C | H |
| ---: | --- | --- | --- | --- |
| 1 | `insert_peg`<br>`stack_blocks`<br>`type_text` | `make_burger`<br>`insert_pen`<br>`fruit_basket` | `desk_cup`<br>`pen_spin`<br>`lift_bucket` | `insert_peg`<br>`hammer`<br>`pen_spin` |
| 2 | `desk_cup`<br>`hammer`<br>`proposal_40_hat_brim` | `desk_drawer`<br>`stack_blocks`<br>`slide_utility_knife` | `assembly_bench`<br>`desk_drawer`<br>`dj_turntable` | `desk_drawer`<br>`make_burger`<br>`open_book` |
| 3 | `bakery_tongs`<br>`slide_utility_knife`<br>`sop_lab_pipetting` | `pen_spin`<br>`rotate_knob`<br>`wooden_labyrinth` | `proposal_31_bottom_book`<br>`swap_dslr_lens`<br>`daily_tabletop_unscrew_bottle_cap` | `pull_jenga_block`<br>`swap_dslr_lens`<br>`solve_burr_puzzle` |
| 4 | `pen_spin`<br>`cube_reorient`<br>`coin_roll` | None / 暂无 | `beanbag_toss`<br>`wooden_labyrinth`<br>`proposal_52_two_tools_apple` | `cube_reorient`<br>`solve_hanoi`<br>`sop_module_repair` |

T4 has no qualifying task yet. H4 covers 3 tasks. Two comparisons help when reviewing D.

目前没有符合 T4 的任务，H4 有 3 项。复核 D 时可参考以下两处区别。

- [Peg and pipette insertion](../src/revobench/insertion.py) both start with three pads. A fixed pinch can seat the square peg for release (D1). The long pipette turns about a grip near one end and needs steady three-point support at depth (D2).<br>
  插销和插移液管的示范都用三指起抓。方销可以固定夹持入座后松开（D1），长移液管由一端夹持，转动时须抗扭，插到规定深度后还要保持三点支撑（D2）。
- In [Desk Pens](TASKS.md#desk_pens), gravity pivots a loose pen in a fixed pinch (D1). In [Double Dice](../src/revobench/dice.py), the fingers actively roll each die in an upturned palm (D4). The controller uses measured orientation to correct tilt in the grasp. T3 remains an estimate of the feedback needed to maintain alignment.<br>
  [桌面收笔](TASKS.zh-CN.md#desk_pens)时，两指固定捏住笔杆，笔靠重力摆正（D1）。[双骰翻面](../src/revobench/dice.py)时，双手掌心朝上，手指主动在掌内滚动骰子（D4）。控制器根据实测朝向持续纠偏，维持对准所需的触觉反馈仍按 T3 估计。

## Required stages and peak scores · 必经阶段与峰值

Use **Peak (Max) + Stage Profile** when the task requires **at least two distinct, verifiable physical subgoals or state transitions**. Each stage should support a meaningful `stage_success()` predicate, such as whether a tool is free of its rack or a lock has disengaged. Record a name, D/T/C levels and one observable reason for each. Stages can overlap. **Omit `stages` for a single goal**, including one repeated goal. Never use an empty or one-element array.

只有当任务包含**至少两个不同且可验证的必经物理子目标或状态转换**时，才使用**峰值与阶段明细（Peak + Stage Profile）**。每段都应能写出有意义的 `stage_success()` 判据，例如工具是否脱架、锁扣是否解开。每段填写名称、D/T/C 等级及一条可观察依据。阶段可以重叠。**单目标任务必须省略 `stages`**，包括只重复同一目标的任务。禁止填空数组或单元素数组。

- **Group motion phases.** Grasp → lift → carry → place or release is one transfer. The two travel thresholds in `slide_utility_knife` bound one continuous cycle. Skip setup choices, waypoints, retries and optional demos.<br>
  **合并动作过程。** 抓取、抬升、搬运、放下或松开合为一次转移。`slide_utility_knife` 的两个行程阈值共同验证一次连续往返。跳过参数选择、轨迹点、重试和可选演示。
- **Merge homogeneous repetitions.** Shelving three books or sorting three loose pens takes one stage within a larger routine. All five fruit deliveries in `fruit_basket` share one goal, so omit `stages`. The three ordered moves in `proposal_27_reindex_tubes` free a bore, fill it and empty the buffer. Keep all three.<br>
  **合并同类重复。** 在多目标任务中，三本书上架、三支散笔分格各计一段。`fruit_basket` 五次放水果都是同一目标，省略 `stages`。`proposal_27_reindex_tubes` 依次腾出原孔、填入另一管、清空暂存孔，三步各有独立目标，须分别保留。
- **Follow the physical checks.** Keep independently verified tool pickup and docking in `bun_weighing` and `fasten_screw`. One button in [Hat Brim](TASKS.md#proposal_40_hat_brim) covers three milestones. Acquire the visor, transfer support in the air, then turn the cap upright and place it. [Beanbag Toss](TASKS.md#beanbag_toss) starts with the bag in hand. [Assembly Bench](TASKS.md#assembly_bench) covers all three stations in any order.<br>
  **按实测判据划分。** `bun_weighing` 和 `fasten_screw` 中独立验证的工具拾取和归架须各自保留。[帽檐交接](TASKS.zh-CN.md#proposal_40_hat_brim)一个按钮包含持檐提起、空中交接、翻正落放三个目标。[沙包抛接](TASKS.zh-CN.md#beanbag_toss)从持包手开始。[装配台](TASKS.zh-CN.md#assembly_bench)覆盖全部三个工位，次序不限。
- **Check the support and target at each step.** [Lift Pot Lid](TASKS.md#lift_pot_lid) has two transfers (D2-T2-C1-H2). Three fingers carry the free lid to a hands-free rest on the table, then regrasp it and seat it level on the pot rim. In [SOP Lab Pipetting](TASKS.md#sop_lab_pipetting) (D3-T2-C1-H2), verify pickup, a dry plunger cycle at the reagent vial mouth, a second cycle about 6 mm above the capped sample tube, and upright docking. Both cycles require spring return. No liquid is simulated.<br>
  **逐步核对承托面与目标。** [提锅盖](TASKS.zh-CN.md#lift_pot_lid)有两次转移（D2-T2-C1-H2）。三指提起自由锅盖，放在桌面并松手待其停稳，再抓起锅盖，水平放回锅沿。[实验室移液器按压](TASKS.zh-CN.md#sop_lab_pipetting)（D3-T2-C1-H2）依次检查取出工具、在试剂瓶口空载按压、在样品管盖上方约 6 毫米处再次空载按压，以及竖直归架。两处均须检查按钮回弹，不模拟液体。

| Axis / 维度 | Aggregation / 聚合约束 |
| --- | --- |
| D, T | `D == max(stage.D)` and `T == max(stage.T)`. A mandatory peak sets the threshold.<br>分别取所有必经阶段的最高等级。 |
| C | `C >= max(stage.C)`. If higher, explain the roles across stages in `rationale.C`. In Jenga the right hand probes and withdraws before the left extracts the same piece. Each stage is C1. The handoff makes the task C3.<br>整体可高于阶段峰值，但必须在 `rationale.C` 说明跨阶段关系。抽积木右手探推撤回，左手接管同一块积木。各阶段 C1，整体 C3。 |
| H | Assign H from dependencies, independently of profile length. Even without `stages`, the required layer order in `make_burger` warrants H2.<br>H 按全程依赖单独评定，不数阶段或按钮。`make_burger` 虽合并同类叠放并省略 `stages`，仍因层间承托顺序要求评 H2。 |

For D levels `1, 1, 1, 1, 4`, the mean is 1.6. Four easy moves cannot remove the need for D4. A second task with five D4 stages has the same peak. The profile distinguishes one demanding stage from five. A future **Task → Stage → Skill** library can add optional `skills` references under a stage while keeping the task code and these rules intact.

若五个阶段的 D 为 `1, 1, 1, 1, 4`，均值 1.6 会掩盖必经的 D4 门槛。全程五步都是 D4 的任务峰值相同，阶段明细可区分一次与五次高要求。未来可在阶段下增加可选的 `skills` 引用，演进为 **Task → Stage → Skill**，保留现有编码与聚合规则。

## Optional RUA tags · 可选 RUA 标签

Use only the following strings in `rua_tags`. Omit the array or use `[]` for direct execution. Tags never change a score. 仅使用下列受控词。直接执行类任务可省略或填空数组，标签不改变四维分值。

| Tag / 标签 | Evidence / 使用依据 |
| --- | --- |
| `active_probing` | Deliberately test a property, such as block resistance. / 主动试探属性，例如积木阻力。 |
| `conditional_branch` | An observation selects the next action, such as whether to probe another block based on resistance and displacement. / 根据观测选择动作，例如依据阻力和位移判断是否试探下一块积木。 |
| `continuous_regulation` | Maintain a quantity during motion, such as load or tilt. / 运动中持续调节载荷、倾角等。 |
| `error_recovery` | Detect failure and use a corrective path to resume. A manual reset alone is insufficient. / 识别失败并采取恢复动作，仅手动重置不计。 |
| `multi_step_planning` | Order distinct subgoals around constraints on intermediate states. / 按中间态约束安排不同子目标的顺序。 |

## Bundled scenes · 内置场景分布

Each row counts tasks once, including those without stages. 每行按任务计数，每题一次，包含无阶段明细的任务。

| DTCH | 1 | 2 | 3 | 4 | Total / 合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D | 24 | 57 | 14 | 6 | 101 |
| T | 4 | 49 | 48 | 0 | 101 |
| C | 35 | 17 | 38 | 11 | 101 |
| H | 28 | 59 | 11 | 3 | 101 |

## Required scoring workflow · 贡献者与 Coding Agent 强制评分流程

1. **Inspect the implementation.** Read the [scene](../src/revobench/scenes/), [skill registration](../src/revobench/skills.py), controller, success and failure checks, and tests. Follow [tabletop verifiers](../src/revobench/tabletop/) where applicable. Identify the full task, control variants and subgoals.<br>
   **读源码。** 核对场景、技能注册、控制器、成功与失败判据和测试，桌面任务追到对应校验器。明确标准完整流程、可选模式和必经子目标。
2. **Calibrate.** Compare each axis to the nearest anchors and apply all four rules. Record a concrete motion or check for each choice. Never infer levels from a title or a screenshot.<br>
   **对标。** 逐维对照相邻锚点与四条铁律，写明具体动作或判据，禁止看名称或截图猜分。
3. **Edit the source of truth.** In [dtch_scores.json](../configs/tasks/dtch_scores.json), keep `rubric_version` at `"1.0"` and `tasks` keyed by sorted scene stems. Supply integer D/T/C/H, `code`, `tactile_status`, all four `rationale` strings and required stages. Copy the code into both the index and detail of [English](TASKS.md) and [Chinese](TASKS.zh-CN.md) catalogs. Update the distribution and affected anchors here.<br>
   **同步数据与文档。** 按场景文件名去扩展名后排序，每题填写四维整数、编码、触觉状态、四条依据和必经阶段。将编码同步至中英文目录总表及各题详情，更新本页分布和受影响的锚点。
4. **Check and review.** Run all commands below from the repository root. Reviewers must compare the changed rationales and stage boundaries to the source. The [checker](../tools/check_task_taxonomy.py) checks consistency, while physical judgments need review.<br>
   **执行门禁与复核。** 在仓库根目录运行以下命令。审阅者须对照源码复查改动的依据与阶段边界，自动校验只负责一致性检查。

```bash
python tools/check_task_taxonomy.py
python tools/asset_sources.py check --usd
python -X utf8 -m unittest discover -s tests
```
