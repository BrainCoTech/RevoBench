"""Exercise Touch.reset on the shipped stages without starting Kit or CUDA."""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pxr import Sdf, Usd

from revobench.tabletop import PAIRS, TASKS

SCENES = Path(__file__).resolve().parents[1] / "src/revobench/scenes"

# Ordered Touch.reset menus from 7bbc7bf. The first entry is the default.
DESK = (
    "carbon_desk_surface", "beige_desk_mat", "monitor_riser", "desktop_canister",
    "paper_ball_1", "paper_ball_2", "wood_lamp_base", "led_light_bulb",
    "wireless_charger_stand", "metal_phone_stand", "smartphone", "headphone_stand",
    "over_ear_headphones",
)
GLASSES = ("Both temples", "object_0_glasses", "frame", "right temple", "left temple")
LEGACY = {
    "assembly_bench": ("fixture", "nut", "gear60", "gear40", "gear20", "plug"),
    "bakery_tongs": ("palm_arm", "fingers_arm", "loaf_1", "loaf_2"),
    "beanbag_toss": ("beanbag",),
    "bun_weighing": (
        "handle", "thumb_press", "left_jaw", "right_jaw",
        "bun_1", "bun_2", "bun_3", "bun_4", "pan",
    ),
    "carry_dutch_oven": ("object_0_dutch_oven",),
    "coffee_handle_turn": ("coffee", "handle"),
    "coin_roll": ("coin",),
    "cube_reorient": ("cube_right",),
    "desk_books": ("book", "cover", "atlas", "alpine"),
    "desk_cup": ("lid", "scoop", "tea_tray", "cup_holder", "cup_forest_green"),
    "desk_drawer": ("drawer", "eraser", "pocket_stapler", "paper_ball_2", "desktop_canister"),
    "desk_glasses": GLASSES,
    "desk_organization": (*DESK, "switch_key"),
    "desk_pens": ("marker", "cap", "cup", "caddy", "blue_pen", "amber_pen", "green_pen"),
    "dj_turntable": ("console", "vinyl", "pad_0", "pad_1", "pad_2", "pad_3"),
    "double_dice_reorient": ("Both dice", "die_a", "die_b"),
    "fasten_screw": (
        "screwdriver_stand", "electric_screwdriver", "workpiece",
        "power_button", "spindle", "screw",
    ),
    "folder_store_pen": (
        "Cover + pen", "object_0_flat_folder", "object_1_insert_pen_pen", "cover", "folder",
    ),
    "fridge_drinks": ("door", "orange", "lime"),
    "fruit_basket": ("apple", "lemon", "lime", "tangerine", "pear", "basket"),
    "hammer": ("hammer_pair_hammer", "hammer_pair_nail_board"),
    "insert_peg": ("peg", "hole"),
    "insert_pen": ("holder", "pen", "neighbor_pen_0", "neighbor_pen_1", "neighbor_pen_2"),
    "insert_pipette": ("pipette", "glassware", "Stand", "Rest0", "Rest2"),
    "install_dimm_power_on": ("chassis", "dimm", "power_unit", "power_cap"),
    "kitchen": (
        "Wok + spatula", "cooking_pot", "meat_chunk_0", "meat_chunk_1", "potato_chunk_0",
        "carrot_slice", "mushroom_slice", "empty_bowl", "spatula",
    ),
    "lift_bucket": ("bucket", "handle"),
    "lift_carton": ("carton",),
    "lift_kettle_lid": ("kettle", "kettle_base"),
    "lift_pot_lid": ("pot", "pot_base"),
    "make_burger": ("bottom_bun", "patty", "cheese", "tomato", "lettuce", "top_bun"),
    "open_book": ("book", "cover"),
    "open_fridge": ("door",),
    "open_stapler": ("stapler", "stapler_base", "magazine"),
    "pen_spin": ("pen",),
    "plug_charger": ("charger", "receptacle"),
    "power_drill": ("power_drill", "drill_board"),
    "pull_jenga_block": tuple(f"b_{i}_{j}" for i in range(7) for j in range(3)),
    "rotate_knob": ("knob_board", "knob"),
    "solve_burr_puzzle": (
        "Both bars", "Frame + post", "burr_workbench", "burr_x0", "burr_x1", "burr_y0",
        "burr_y1", "burr_z0", "burr_z1",
    ),
    "sop_lab_pipetting": (
        "reagent_vial", "tube_rack", "sample_tube", "tube_cap", "pipette_stand",
        "micropipette", "plunger",
    ),
    "stack_blocks": (
        "object_0_primitive_cube", "object_1_primitive_cube", "object_2_primitive_cylinder",
    ),
    "swap_dslr_lens": (
        "Camera + 50mm", "Camera + 85mm", "workbench_mat", "dslr_body", "lens_prime", "lens_tele",
    ),
    "type_text": ("keyboard", *(f"key_{i:02d}" for i in range(61))),
    "wooden_labyrinth": ("labyrinth_board", "steel_marble"),
}


class TactileTargets(unittest.TestCase):
    def make_touch(self):
        omni = MagicMock()
        modules = {"omni": omni, "torch": MagicMock(), "revobench.contact": MagicMock()}
        with patch.dict(sys.modules, modules):
            from revobench.tactile import Touch

        touch = Touch.__new__(Touch)
        touch.menu = MagicMock()
        return touch, omni

    def test_keyboard_binds_solid_caps_in_hand_order(self):
        touch, omni = self.make_touch()
        touch.stage = Usd.Stage.Open(str(SCENES / "type_text.usda"))
        touch.sensor = MagicMock()

        def combo(index, *labels, **kwargs):
            widget = MagicMock()
            widget.model.get_item_value_model().as_int = index
            return widget

        omni.ui.ComboBox.side_effect = combo
        touch.reset()
        model = touch.stage.GetPrimAtPath("/World/Objects/keyboard/Model")
        for keys in (("key_18", "key_52"), ("key_41", "key_23")):
            touch.select(keys)
            touch.bind()
            caps = tuple(model.GetChild(k).GetChild("cap") for k in keys)
            self.assertTrue(all(caps))
            touch.sensor.bind.assert_called_with(caps)
        touch.select("key_34")
        touch.bind()
        touch.sensor.bind.assert_called_with(model.GetChild("key_34").GetChild("cap"))
        touch.reset()
        self.assertEqual(tuple(touch.targets), LEGACY["type_text"])

    def test_desk_glasses_binds_full_folded_stack_for_both_hands(self):
        touch, _ = self.make_touch()
        touch.stage = Usd.Stage.Open(str(SCENES / "desk_glasses.usda"))
        touch.reset()
        expected = ("body_8", "leg2_6", "leg1_7")
        for label in ("Both temples", "frame"):
            with self.subTest(label=label):
                sides = touch.targets[label]
                self.assertEqual(tuple(map(body_names, sides)), (expected, expected))

    def test_all_scene_menus(self):
        paths = sorted(SCENES.glob("*.usda"))
        self.assertEqual(len(LEGACY), 45)
        self.assertEqual(len(paths), 76 + 25)
        self.assertEqual({p.stem for p in paths}, LEGACY.keys() | TASKS.keys())
        touch, omni = self.make_touch()
        stage = Usd.Stage.CreateInMemory()
        edits = Sdf.Layer.CreateAnonymous("motion")
        for path in paths:
            for mounted in (False, True):
                with self.subTest(scene=path.stem, mounted=mounted):
                    if mounted:
                        stage.GetSessionLayer().subLayerPaths = [edits.identifier, str(path)]
                        touch.stage = stage
                    else:
                        touch.stage = Usd.Stage.Open(str(path))
                    omni.ui.ComboBox.reset_mock()
                    touch.reset()
                    if path.stem in LEGACY:
                        expected = LEGACY[path.stem]
                        self.assertEqual(touch.follow_targets, set())
                    else:
                        label = TASKS[path.stem].target
                        objects = touch.stage.GetPrimAtPath("/World/Objects")
                        expected = (label, *objects.GetChildrenNames())
                        self.assertEqual(touch.follow_targets, {label})
                        bodies = tuple(map(body_names, touch.targets[label]))
                        self.assertEqual(bodies, PAIRS[label])
                    self.assertEqual(tuple(touch.targets), expected)
                    omni.ui.ComboBox.assert_called_once_with(0, *expected, identifier="target")


def body_names(target):
    if isinstance(target, tuple):
        return tuple(p.GetName() for p in target)
    return target.GetName()
