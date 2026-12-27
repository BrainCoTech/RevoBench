# Contributing to RevoBench · 贡献指南

Use this checklist for every new or changed task. It applies to contributors and coding agents alike. 新增或修改任务时，贡献者和 Coding Agent 都须完成以下检查。

## Before submitting · 提交前自检

- [ ] **Read the task.** Trace the scene ID through the [scene layers](src/revobench/scenes/), [skill registration](src/revobench/skills.py), controller, physical success and failure checks, and tests. Identify required outcomes and optional controls.<br>
  **核实任务。** 从场景和技能注册追到控制器、物理成败判据与测试，区分必经目标和可选操作。
- [ ] **Verify assets.** Use package-relative USD references. If packaged assets change, document sources and licenses in the [asset catalog](docs/ASSET_CATALOG.md), create the next `configs/assets/v<N>.json` with file hashes and update `selection` and `selection_sha256` in the [source catalog](configs/assets/source_catalog.json). Keep historical selections intact.<br>
  **核验资产。** USD 引用使用包内相对路径。随包资产变更时，补全来源与许可，生成下一版文件哈希清单，同步来源清单的版本指向和摘要，保留历版清单。
- [ ] **Score the task.** Apply the [DTCH rubric](docs/TASK_TAXONOMY.md) and its anchors. Update the [scores](configs/tasks/dtch_scores.json), required stages, distribution and affected anchors. Coding agents must justify each level from the implementation. Never inflate scores based on apparent precision, button count or the presence of sensors.<br>
  **逐维打分。** 按规范和锚点更新评分、必经阶段、分布与受影响的锚点。Coding Agent 必须给出源码依据，禁止按表面精度、按钮数或传感器配置虚标。
- [ ] **Sync both languages.** Check the index and detail in [English](docs/TASKS.md) and [中文](docs/TASKS.zh-CN.md), launch commands, thumbnails, skill notes and both READMEs. Publish recordings as GitHub Release assets and link them from [Task videos](docs/TASK_VIDEOS.md). Keep video files out of Git.<br>
  **同步双语文档。** 核对两份任务目录的总表与详情、启动命令、缩略图、技能说明及双语 README。视频发布到 GitHub Release，更新任务视频索引，视频文件不入 Git。

## Required checks · 必须通过的检查

Run from the repository root with Python 3.11, project dependencies and `usd-core` available. 在已安装项目依赖和 `usd-core` 的 Python 3.11 环境中，从仓库根目录执行。

```bash
python tools/check_task_taxonomy.py
python tools/asset_sources.py check --usd
python -X utf8 -m unittest discover -s tests -p "test_*.py"
```

The standard suite uses `unittest`. Only the video encoding and decoding tests skip when `imageio-ffmpeg` is unavailable. Install the optional development dependencies to run all cases with either runner.

标准测试使用 `unittest`。缺少 `imageio-ffmpeg` 时仅跳过视频编解码测试。安装可选开发依赖后，使用 `unittest` 或 `pytest` 均可运行全部用例。

```bash
python -m pip install -e ".[dev]"
python -X utf8 -m pytest
```

Include the affected IDs, changes to acceptance checks or scores, evidence for any higher level and test results in your review request. Inspect the diff for local paths and unpublished material. Coding agents must report any checks they could not complete.

提交审阅时列出任务 ID、判据或评分变化、升档依据及测试结果。检查差异，排除本机路径和未公开资料。Coding Agent 必须如实说明未完成的检查。
