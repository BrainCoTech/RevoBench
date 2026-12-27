"""Check the bundled scenes, DTCH scores and bilingual task catalogs without Kit."""

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCORES = "configs/tasks/dtch_scores.json"
RUBRIC = "docs/TASK_TAXONOMY.md"
CATALOGS = ("docs/TASKS.md", "docs/TASKS.zh-CN.md")
AXES = "DTCH"
LEVELS = range(1, 5)
RUA_TAGS = {
    "active_probing",
    "conditional_branch",
    "continuous_regulation",
    "error_recovery",
    "multi_step_planning",
}

# Check all published taxonomy surfaces, including examples in the checker and tests.
PRIVATE_REFERENCE = re.compile(
    r"(?<!\w)[a-z]:[\\/]|\\\\[\w.-]+\\|file:/{2}"
    r"|(?<![\w.])(?:~|/(?:users|home|root|mnt|tmp|volumes))/"
    r"|\b(?:localhost(?=[:/])|gpu\d+|bench\d+\.csv)\b"
    r"|\b(?:(?:10|127)\.\d+|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d+\.\d+\b",
    re.IGNORECASE,
)


def check_public_text(text, source):
    match = PRIVATE_REFERENCE.search(text)
    if match:
        line = text.count("\n", 0, match.start()) + 1
        raise ValueError(f"{source}:{line} contains a local or private reference")


def unique_object(pairs):
    # A duplicate task would otherwise silently replace the first rating.
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def require_text(record, key, where):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}.{key} must be a non-empty string")


def check_levels(record, axes, where):
    if not isinstance(record, dict):
        raise ValueError(f"{where} must be an object")
    for axis in axes:
        value = record.get(axis)
        if type(value) is not int or value not in LEVELS:
            raise ValueError(f"{where}.{axis} must be an integer from 1 to 4")


def check_stages(task, task_id):
    stages = task["stages"]
    if not isinstance(stages, list) or len(stages) < 2:
        raise ValueError(f"{task_id}.stages must be omitted or an array of at least two entries")
    for index, stage in enumerate(stages):
        where = f"{task_id}.stages[{index}]"
        check_levels(stage, "DTC", where)
        require_text(stage, "name", where)
        require_text(stage, "rationale", where)

    for axis in "DT":
        peak = max(stage[axis] for stage in stages)
        if task[axis] != peak:
            raise ValueError(f"{task_id}.{axis} must equal stage peak {peak}")
    # For higher C the required rationale.C explains cooperation across stages.
    # The reviewer checks its meaning against the controller.
    peak = max(stage["C"] for stage in stages)
    if task["C"] < peak:
        raise ValueError(f"{task_id}.C must be at least the stage peak {peak}")


def check_ids(ids, expected, where):
    actual, expected = set(ids), set(expected)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"{where} IDs differ: missing {missing}, unexpected {extra}")
    if len(ids) != len(actual):
        raise ValueError(f"{where} has duplicate task IDs")


def validate_scores(data, scene_ids):
    if not isinstance(data, dict) or data.get("rubric_version") != "1.0":
        raise ValueError('expected rubric_version "1.0"')
    tasks = data.get("tasks")
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError("tasks must be a non-empty object")
    check_ids(tasks, scene_ids, SCORES)
    if list(tasks) != sorted(tasks):
        raise ValueError("tasks must be sorted alphabetically by task ID")
    for task_id, task in tasks.items():
        check_levels(task, AXES, task_id)
        code = "-".join(f"{axis}{task[axis]}" for axis in AXES)
        if task.get("code") != code:
            raise ValueError(f"{task_id}.code must be {code}")
        if task.get("tactile_status") not in ("estimated", "verified"):
            raise ValueError(f"{task_id}.tactile_status must be estimated or verified")
        rationale = task.get("rationale")
        if not isinstance(rationale, dict):
            raise ValueError(f"{task_id}.rationale must be an object")
        for axis in AXES:
            require_text(rationale, axis, f"{task_id}.rationale")
        tags = task.get("rua_tags", [])
        if not isinstance(tags, list) or any(
            not isinstance(tag, str) or tag not in RUA_TAGS for tag in tags
        ):
            raise ValueError(f"{task_id}.rua_tags must be an array of controlled tags")
        if "stages" in task:
            check_stages(task, task_id)
    return tasks


def table(text, header, where):
    """Read one pipe table with the given header, stopping at the first non-row."""

    def cells(line):
        return [cell.strip() for cell in line.rstrip()[1:-1].split("|")]

    lines = text.splitlines()
    starts = [
        i for i, line in enumerate(lines)
        if line.startswith("|") and line.rstrip().endswith("|") and cells(line) == header
    ]
    if len(starts) != 1:
        raise ValueError(f"{where} needs one table with columns {header}")
    start = starts[0] + 1
    rows = []
    for line in lines[start:]:
        if not line.startswith("|"):
            break
        row = cells(line)
        if not line.rstrip().endswith("|") or len(row) != len(header):
            raise ValueError(f"{where} has a malformed table row")
        rows.append(row)
    if not rows or not all(re.fullmatch(r":?-+:?", cell) for cell in rows[0]):
        raise ValueError(f"{where} needs a table separator")
    return rows[1:]


def check_catalog(text, tasks, source):
    chinese = source.endswith(".zh-CN.md")
    intro, *sections = re.split(r'^<a id="([^"]+)"></a>$', text, flags=re.MULTILINE)
    if "](TASK_TAXONOMY.md)" not in intro:
        raise ValueError(f"{source} needs a taxonomy link")
    header = ["#", "任务" if chinese else "Task", "Task ID", "DTCH", "Skills"]
    rows = table(intro, header, source)
    ids = [row[2].strip("`") for row in rows]
    check_ids(ids, tasks, f"{source} index")
    for task_id, row in zip(ids, rows):
        _, link, name, score, _ = row
        if not link.endswith(f"](#{task_id})") or name != f"`{task_id}`":
            raise ValueError(f"{source} index has the wrong link or ID for {task_id}")
        if score != f"`{tasks[task_id]['code']}`":
            raise ValueError(f"{source} index DTCH mismatch for {task_id}")

    anchors = sections[::2]
    check_ids(anchors, tasks, f"{source} details")
    prefix = "- **DTCH**" + ("：" if chinese else ": ")
    for task_id, section in zip(anchors, sections[1::2]):
        lines = section.splitlines()
        headings = [line for line in lines if line.startswith("### ")]
        if len(headings) != 1 or not headings[0].endswith(f"(`{task_id}`)"):
            raise ValueError(f"{source} heading mismatch for {task_id}")
        scores = [line for line in lines if line.startswith("- **DTCH**")]
        if scores != [f"{prefix}`{tasks[task_id]['code']}`"]:
            raise ValueError(f"{source} detail DTCH mismatch for {task_id}")


def check_rubric(text, tasks):
    counts = {axis: Counter(t[axis] for t in tasks.values()) for axis in AXES}
    header = ["DTCH", "1", "2", "3", "4", "Total / 合计"]
    rows = table(text, header, RUBRIC)
    if [row[0] for row in rows] != list(AXES):
        raise ValueError(f"{RUBRIC} distribution needs one row per axis in DTCH order")
    for axis, *numbers in rows:
        expected = [str(counts[axis][level]) for level in LEVELS] + [str(len(tasks))]
        if numbers != expected:
            raise ValueError(f"{RUBRIC} {axis} distribution should be {expected}")

    anchors = table(text, ["Level / 等级", *AXES], RUBRIC)
    if [row[0] for row in anchors] != list(map(str, LEVELS)):
        raise ValueError(f"{RUBRIC} needs anchor rows 1 through 4")
    for level, row in zip(LEVELS, anchors):
        for axis, cell in zip(AXES, row[1:]):
            examples = re.findall(r"`([^`]+)`", cell)
            minimum = min(2, counts[axis][level])
            if not minimum <= len(examples) <= 3 or len(set(examples)) != len(examples):
                raise ValueError(f"{RUBRIC} check the number of {axis}{level} anchors")
            for task_id in examples:
                if task_id not in tasks or tasks[task_id][axis] != level:
                    raise ValueError(f"{RUBRIC} invalid {axis}{level} anchor {task_id}")


def check_repository(root=ROOT):
    def read(path):
        text = (root / path).read_text(encoding="utf-8")
        check_public_text(text, path)
        return text

    scene_ids = {p.stem for p in (root / "src/revobench/scenes").glob("*.usda") if p.is_file()}
    data = json.loads(read(SCORES), object_pairs_hook=unique_object)
    tasks = validate_scores(data, scene_ids)
    for path in CATALOGS:
        check_catalog(read(path), tasks, path)
    check_rubric(read(RUBRIC), tasks)
    for path in ("README.md", "README.zh-CN.md"):
        text = read(path)
        for link in (RUBRIC, "CONTRIBUTING.md"):
            if f"]({link})" not in text:
                raise ValueError(f"{path} needs a link to {link}")
    for path in ("CONTRIBUTING.md", "tools/check_task_taxonomy.py", "tests/test_task_taxonomy.py"):
        read(path)
    return len(tasks)


if __name__ == "__main__":
    try:
        count = check_repository()
    except (OSError, ValueError) as error:
        sys.exit(f"Task taxonomy check failed: {error}")
    print(f"Verified DTCH scores, catalogs, distribution and anchors for {count} scenes.")
