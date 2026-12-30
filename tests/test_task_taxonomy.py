"""Regression and rejection tests for the public DTCH data contract."""

import json
import re
import unittest

from tools import check_task_taxonomy as taxonomy


class ScoreValidation(unittest.TestCase):
    def setUp(self):
        self.stage = {
            "name": "Raise",
            "D": 2,
            "T": 3,
            "C": 1,
            "rationale": "Hold the rim against slip.",
        }
        self.task = {
            "D": 2,
            "T": 3,
            "C": 3,
            "H": 2,
            "code": "D2-T3-C3-H2",
            "tactile_status": "estimated",
            "rationale": {
                "D": "Three pads hold the rim.",
                "T": "Maintain the load as it tips.",
                "C": "The left hand raises the rim for the right hand to take over.",
                "H": "Raise and then seat the rim.",
            },
            "stages": [
                self.stage,
                dict(self.stage, name="Seat", T=2, rationale="Confirm support."),
            ],
            "rua_tags": ["continuous_regulation"],
        }
        self.data = {"rubric_version": "1.0", "tasks": {"rim": self.task}}

    def check(self):
        return taxonomy.validate_scores(self.data, {"rim"})

    def test_handoff_can_exceed_stage_coordination(self):
        self.assertEqual(self.check()["rim"]["C"], 3)

    def test_verified_single_goal_without_optional_fields(self):
        del self.task["stages"], self.task["rua_tags"]
        self.task["tactile_status"] = "verified"
        self.check()

    def test_version_must_match(self):
        self.data["rubric_version"] = 1.0
        with self.assertRaisesRegex(ValueError, "rubric_version"):
            self.check()

    def test_missing_task(self):
        with self.assertRaisesRegex(ValueError, "missing.*second"):
            taxonomy.validate_scores(self.data, {"rim", "second"})

    def test_extra_task(self):
        self.data["tasks"]["unexpected"] = self.task
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.check()

    def test_task_order(self):
        self.data["tasks"]["first"] = self.task
        with self.assertRaisesRegex(ValueError, "sorted"):
            taxonomy.validate_scores(self.data, {"rim", "first"})

    def test_duplicate_json_key(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"rim": {}, "rim": {}}', object_pairs_hook=taxonomy.unique_object)

    def test_levels_reject_non_integers_and_out_of_range(self):
        for record, axes in ((self.task, "DTCH"), (self.stage, "DTC")):
            for axis in axes:
                original = record[axis]
                for value in (0, 5, True, 2.0, "2", None):
                    with self.subTest(axis=axis, value=value, axes=axes):
                        record[axis] = value
                        with self.assertRaisesRegex(ValueError, "integer"):
                            self.check()
                record[axis] = original

    def test_wrong_code(self):
        self.task["code"] = "D2-T3-C3-H1"
        with self.assertRaisesRegex(ValueError, "code"):
            self.check()

    def test_invalid_tactile_status(self):
        self.task["tactile_status"] = "pending"
        with self.assertRaisesRegex(ValueError, "tactile_status"):
            self.check()

    def test_empty_rationale_including_handoff(self):
        reasons = self.task["rationale"]
        for axis in "DTCH":
            original = reasons[axis]
            with self.subTest(axis=axis):
                reasons[axis] = "  "
                with self.assertRaisesRegex(ValueError, f"rationale.{axis}"):
                    self.check()
            reasons[axis] = original

    def test_invalid_tags(self):
        for value in (["invented"], "active_probing", [None], [[]], None):
            with self.subTest(value=value):
                self.task["rua_tags"] = value
                with self.assertRaisesRegex(ValueError, "rua_tags"):
                    self.check()

    def test_single_stage_must_be_omitted(self):
        self.task["stages"] = [self.stage]
        with self.assertRaisesRegex(ValueError, r"rim\.stages.*at least two"):
            self.check()

    def test_empty_or_malformed_stages(self):
        for value in ([], {}, None, [None, self.stage]):
            with self.subTest(value=value):
                self.task["stages"] = value
                with self.assertRaisesRegex(ValueError, "stages"):
                    self.check()

    def test_stage_text_required(self):
        for key in ("name", "rationale"):
            original = self.stage.pop(key)
            for value in (None, " ", 1):
                with self.subTest(key=key, value=value):
                    self.stage[key] = value
                    with self.assertRaisesRegex(ValueError, key):
                        self.check()
            self.stage[key] = original

    def test_d_must_equal_stage_peak(self):
        self.stage["D"] = 3
        with self.assertRaisesRegex(ValueError, "D must equal stage peak"):
            self.check()

    def test_t_cannot_exceed_peak(self):
        self.stage["T"] = 2
        with self.assertRaisesRegex(ValueError, "T must equal stage peak"):
            self.check()

    def test_c_cannot_be_below_peak(self):
        self.stage["C"] = 4
        with self.assertRaisesRegex(ValueError, "C must be at least the stage peak"):
            self.check()


class RepositoryTaxonomy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = (taxonomy.ROOT / taxonomy.SCORES).read_text(encoding="utf-8")
        cls.tasks = json.loads(data)["tasks"]
        cls.rubric = (taxonomy.ROOT / taxonomy.RUBRIC).read_text(encoding="utf-8")

    def test_complete_repository(self):
        self.assertEqual(len(self.tasks), 76 + 25)
        self.assertNotIn("real2sim_desk_tidy", self.tasks)
        self.assertNotIn("fold_glasses", self.tasks)
        self.assertNotIn("cup_hang", self.tasks)
        self.assertNotIn("marker_capping", self.tasks)
        self.assertEqual(taxonomy.check_repository(), len(self.tasks))

    def test_task_thumbnails_and_video_links(self):
        docs = taxonomy.ROOT / "docs"
        thumbnails = {path.stem for path in (docs / "images/tasks").glob("*.jpg")}
        self.assertEqual(thumbnails, set(self.tasks))
        videos = (docs / "TASK_VIDEOS.md").read_text(encoding="utf-8")
        image = re.compile(r"images/tasks/(\w+)\.jpg")
        self.assertLessEqual(set(image.findall(videos)), thumbnails)
        for catalog in taxonomy.CATALOGS:
            with self.subTest(catalog=catalog):
                path = taxonomy.ROOT / catalog
                self.assertEqual(set(image.findall(path.read_text(encoding="utf-8"))), thumbnails)
                links = re.findall(rf"\]\({re.escape(path.name)}#(\w+)\)", videos)
                self.assertLessEqual(set(links), self.tasks.keys())

    def test_single_button_milestones(self):
        for task_id in (
            "proposal_40_hat_brim",
            "proposal_58_wipe_plate_faces",
            "proposal_65_book_ramp_ball",
            "proposal_76_utensil_safe_handover",
        ):
            with self.subTest(task_id=task_id):
                self.assertGreaterEqual(len(self.tasks[task_id]["stages"]), 2)

    def test_public_calibration_boundaries(self):
        self.assertEqual(self.tasks["double_dice_reorient"]["code"], "D4-T3-C2-H1")
        self.assertEqual(self.tasks["double_dice_reorient"]["tactile_status"], "estimated")
        self.assertEqual(self.tasks["slide_utility_knife"]["D"], 3)
        self.assertEqual(self.tasks["pull_jenga_block"]["T"], 3)
        self.assertEqual(self.tasks["proposal_31_bottom_book"]["C"], 3)
        self.assertEqual(self.tasks["make_burger"]["H"], 2)
        self.assertEqual(self.tasks["proposal_38_two_bottles_one_grasp"]["code"], "D3-T2-C1-H1")
        self.assertEqual(self.tasks["proposal_07_turn_bread"]["code"], "D2-T3-C4-H2")

    def test_single_transfers_cycles_and_repetitions_omit_stages(self):
        for task_id in (
            "carry_dutch_oven",
            "double_dice_reorient",
            "fruit_basket",
            "make_burger",
            "proposal_24_pack_tetris",
            "proposal_38_two_bottles_one_grasp",
            "slide_utility_knife",
        ):
            with self.subTest(task_id=task_id):
                self.assertNotIn("stages", self.tasks[task_id])

    def test_required_milestones_and_peaks(self):
        expected = {
            "bun_weighing": ("D3-T2-C1-H2", 3),
            "desk_books": ("D1-T2-C3-H2", 2),
            "desk_pens": ("D1-T2-C3-H2", 3),
            "fasten_screw": ("D3-T3-C1-H2", 3),
            "lift_pot_lid": ("D2-T2-C1-H2", 2),
            "proposal_27_reindex_tubes": ("D1-T2-C1-H3", 3),
            "proposal_58_wipe_plate_faces": ("D2-T3-C3-H3", 4),
            "proposal_65_book_ramp_ball": ("D2-T2-C2-H2", 2),
            "proposal_71_meter_dice_cup": ("D2-T3-C2-H2", 3),
            "sop_lab_pipetting": ("D3-T2-C1-H2", 4),
        }
        for task_id, (code, count) in expected.items():
            with self.subTest(task_id=task_id):
                task = self.tasks[task_id]
                self.assertEqual(task["code"], code)
                self.assertEqual(len(task["stages"]), count)

    def test_each_catalog_rejects_index_and_detail_drift(self):
        task_id = "assembly_bench"
        code = self.tasks[task_id]["code"]
        for path in taxonomy.CATALOGS:
            text = (taxonomy.ROOT / path).read_text(encoding="utf-8")
            index, anchor, rest = text.partition(f'<a id="{task_id}"></a>')
            for section, broken in (
                ("index", index.replace(code, "D1-T1-C1-H1", 1) + anchor + rest),
                ("detail", index + anchor + rest.replace(code, "D1-T1-C1-H1", 1)),
            ):
                with self.subTest(path=path, section=section):
                    with self.assertRaisesRegex(ValueError, f"{section} DTCH mismatch"):
                        taxonomy.check_catalog(broken, self.tasks, path)

    def test_duplicate_or_missing_catalog_entry(self):
        path = taxonomy.CATALOGS[0]
        text = (taxonomy.ROOT / path).read_text(encoding="utf-8")
        for prefix in ("| 1 |", "- **DTCH**"):
            line = next(row for row in text.splitlines(keepends=True) if row.startswith(prefix))
            for replacement in ("", line * 2):
                with self.subTest(prefix=prefix, duplicate=bool(replacement)):
                    with self.assertRaises(ValueError):
                        taxonomy.check_catalog(text.replace(line, replacement, 1), self.tasks, path)

    def test_detail_heading_must_match_anchor(self):
        path = taxonomy.CATALOGS[0]
        text = (taxonomy.ROOT / path).read_text(encoding="utf-8")
        bad = text.replace("(`assembly_bench`)", "(`bakery_tongs`)", 1)
        with self.assertRaisesRegex(ValueError, "heading mismatch"):
            taxonomy.check_catalog(bad, self.tasks, path)

    def test_distribution_drift(self):
        row = next(line for line in self.rubric.splitlines() if line.startswith("| T |"))
        cells = row.split("|")
        cells[2] = " 999 "
        with self.assertRaisesRegex(ValueError, "T distribution"):
            taxonomy.check_rubric(self.rubric.replace(row, "|".join(cells)), self.tasks)

    def test_incorrect_anchor(self):
        bad = self.rubric.replace("| 1 | `insert_peg`", "| 1 | `cube_reorient`", 1)
        with self.assertRaisesRegex(ValueError, "invalid D1 anchor"):
            taxonomy.check_rubric(bad, self.tasks)

    def test_private_references(self):
        slash = chr(92)
        for value in (
            "X" + ":" + slash + "work" + slash + "project",
            "/" + "home" + "/example/project",
            slash * 2 + "server" + slash + "share",
            ".".join(("192", "168", "1", "2")),
            "gpu" + "42",
            "bench" + "123.csv",
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "private reference"):
                    taxonomy.check_public_text(value, "example")


if __name__ == "__main__":
    unittest.main()
