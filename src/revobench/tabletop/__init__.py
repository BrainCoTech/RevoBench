"""Native Public PhysX skill registrations for the review scene."""

from .apple import TransferApple
from .book_ramp import BookRampBall
from .bottles import MoveBottles
from .bottom_book import ExtractBottomBook
from .bread import TurnBread
from .brushpen import ExtractBrushpen
from .can_pyramid import CanPyramid
from .concert_cello import ConcertCello
from .concert_harp import ConcertHarp
from .concert_harp_model import STRINGS
from .cup_to_cup import CupToCup
from .drumkit import Drumkit
from .erase import Erase
from .faces import WipeFaces
from .handover import UtensilHandover
from .hat import RegripHat
from .knife import Knife
from .l_piece import ExtractL
from .level import LevelPlate
from .meter import MeterDice
from .putt_golf_ball import PuttGolfBall
from .roll import RollAndCatch
from .roller_sponge import RollerSponge
from .scrub import Scrub
from .skillet import LoadedSkillet
from .stamp import StampNotebook
from .sweep import Sweep
from .tetris import PackTetris
from .tie_cow_hitch import TieCowHitch
from .tubes import SwapTubes
from .unroll_bamboo_mat import UnrollBambooMat
from .unscrew import Unscrew
from .assemble_gears import AssembleGears
from .battery_gap import BatteryGap
from .chopsticks_transfer import ChopsticksTransfer
from .deal_cards import DealCards
from .desktop_gpu import DesktopGPU
from .edge_plate import EdgePlate
from .fold_phone import FoldPhone
from .handoff_dumbbell import HandoffDumbbell
from .hanoi import SolveHanoi
from .hanzi_writing import HanziWriting
from .invert_bowl import InvertBowl
from .kettle_pour import KettlePour
from .lift_basket import LiftBasket
from .module_repair import ModuleRepair
from .open_laptop import OpenLaptop
from .operate_scissors import OperateScissors
from .pliers_nut import PliersNut
from .qc_packaging import QCPackaging
from .remote_regrasp import RemoteRegrasp
from .screwdriving import Screwdriving
from .separate_cups import SeparateCups
from .spoon_ball import SpoonBall
from .tray_carry import TrayCarry
from .tray_exchange import TrayExchange
from .tube_cap import RotateTubeCap

# Left and right MT targets. A tuple combines independently moving bodies.
PAIRS = {
    Knife.target: ("knife", ("knife", "slider")),
    Scrub.target: ("mug", "brush"),
    Unscrew.target: ("bottle", "cap"),
    Sweep.target: ("dustpan", "brush"),
    Erase.target: ("chalkboard", "eraser"),
    TurnBread.target: ("fork", "spatula"),
    ExtractBrushpen.target: ("book", "brushpen"),
    PackTetris.target: (("tee", "bar"), ("zig", "ell")),
    SwapTubes.target: (("ruby", "amber", "azure"), ("ruby", "amber", "azure")),
    ExtractL.target: ("l_piece", "l_piece"),
    ExtractBottomBook.target: ("notebook", "book"),
    MoveBottles.target: (("perfume", "oil"), ("perfume", "oil")),
    RegripHat.target: ("cap", "cap"),
    RollAndCatch.target: ("baseball", "baseball"),
    StampNotebook.target: ("stamp", "stamp"),
    TransferApple.target: ("spoon", "spatula"),
    RollerSponge.target: ("pin", "pin"),
    WipeFaces.target: ("dish", "pad"),
    LevelPlate.target: ("platter", "platter"),
    BookRampBall.target: ("ramp", "golf"),
    MeterDice.target: ("measure", ("one", "two", "three")),
    CupToCup.target: ("source", "receiver"),
    CanPyramid.target: ("left_can", ("right_can", "top_can")),
    UtensilHandover.target: ("knife", "knife"),
    LoadedSkillet.target: ("skillet", "skillet"),
    PuttGolfBall.target: ("putter", "putter"),
    UnrollBambooMat.target: (UnrollBambooMat.slats, UnrollBambooMat.slats),
    TieCowHitch.target: (TieCowHitch.strands, TieCowHitch.strands),
    Drumkit.target: ("left_drumstick", "right_drumstick"),
    ConcertHarp.target: (STRINGS, STRINGS),
    ConcertCello.target: ("cello", "cello_bow"),
    ChopsticksTransfer.target: ChopsticksTransfer.pairs,
    DealCards.target: DealCards.pairs,
    HanziWriting.target: ("pen", "pen"),
    EdgePlate.target: ("plate_1", "plate_1"),
    HandoffDumbbell.target: ("dumbbell_1", "dumbbell_1"),
    Screwdriving.target: (("screwdriver", "screwdriver_bit"), ("screwdriver", "screwdriver_bit")),
    ModuleRepair.target: ModuleRepair.pairs,
    AssembleGears.target: (("large", "medium", "small"), ("large", "medium", "small")),
    RemoteRegrasp.target: (("remote_1",), ("remote_1",)),
    SpoonBall.target: (("spoon_1", "bowl", "ball"), ("spoon_1", "bowl", "ball")),
    InvertBowl.target: (("bowl", "plate_1"), ("bowl", "plate_1")),
    TrayExchange.target: (("tray", "soupcan_1", "meatcan_1"), ("tray", "soupcan_1", "meatcan_1")),
    SeparateCups.target: ("cup_b_1", "cup_a_1"),
    PliersNut.target: (("pliers_1",), ("pliers_1",)),
    FoldPhone.target: (("object_0_huawei_phone",), ("object_0_huawei_phone",)),
    DesktopGPU.target: DesktopGPU.pairs,
    OpenLaptop.target: (("displayer", "base"), ("displayer", "base")),
    TrayCarry.target: TrayCarry.pairs,
    SolveHanoi.target: (("large", "medium", "small"), ("large", "medium", "small")),
    QCPackaging.target: (
        ("sop_pkg_product", "sop_pkg_manual_card", "sop_pkg_box", "sop_pkg_scanner", "sop_pkg_stamp"),
        ("sop_pkg_product", "sop_pkg_manual_card", "sop_pkg_box", "sop_pkg_scanner", "sop_pkg_stamp"),
    ),
    KettlePour.target: (("kettle", "cup"), ("kettle", "cup")),
    LiftBasket.target: ("object_0_shopping_basket", "object_0_shopping_basket"),
    BatteryGap.target: (("battery_1", "tea_1", "coffee_1"), ("battery_1", "tea_1", "coffee_1")),
    OperateScissors.target: OperateScissors.pairs,
    RotateTubeCap.target: ("body_link", ("body_link", "cap_link")),
}
TASKS = {
    "slide_utility_knife": Knife,
    "daily_tabletop_scrub_cup_interior": Scrub,
    "daily_tabletop_sweep_waste_into_dustpan": Sweep,
    "daily_tabletop_unscrew_bottle_cap": Unscrew,
    "proposal_05_erase_board": Erase,
    "proposal_07_turn_bread": TurnBread,
    "proposal_16_extract_brushpen": ExtractBrushpen,
    "proposal_24_pack_tetris": PackTetris,
    "proposal_27_reindex_tubes": SwapTubes,
    "proposal_28_extract_l_piece": ExtractL,
    "proposal_31_bottom_book": ExtractBottomBook,
    "proposal_38_two_bottles_one_grasp": MoveBottles,
    "proposal_40_hat_brim": RegripHat,
    "proposal_43_roll_and_catch": RollAndCatch,
    "proposal_50_stamp_notebook": StampNotebook,
    "proposal_52_two_tools_apple": TransferApple,
    "proposal_55_roller_sponge": RollerSponge,
    "proposal_58_wipe_plate_faces": WipeFaces,
    "proposal_63_ball_plate_level": LevelPlate,
    "proposal_65_book_ramp_ball": BookRampBall,
    "proposal_71_meter_dice_cup": MeterDice,
    "proposal_72_cup_to_cup_ball": CupToCup,
    "proposal_75_can_pyramid": CanPyramid,
    "proposal_76_utensil_safe_handover": UtensilHandover,
    "proposal_91_loaded_skillet_support": LoadedSkillet,
    "putt_golf_ball": PuttGolfBall,
    "unroll_bamboo_mat": UnrollBambooMat,
    "tie_cow_hitch": TieCowHitch,
    "drumkit": Drumkit,
    "concert_harp": ConcertHarp,
    "concert_cello": ConcertCello,
    "chopsticks_transfer": ChopsticksTransfer,
    "daily_tabletop_deal_playing_cards": DealCards,
    "hanzi_pen_writing": HanziWriting,
    "proposal_88_edge_plate_retrieve": EdgePlate,
    "proposal_39_handoff_dumbbell": HandoffDumbbell,
    "screwdriving": Screwdriving,
    "sop_module_repair": ModuleRepair,
    "assemble_gears": AssembleGears,
    "proposal_15_remote_regrasp": RemoteRegrasp,
    "proposal_02_spoon_ball": SpoonBall,
    "proposal_68_invert_bowl_plate": InvertBowl,
    "proposal_100_balanced_tray_exchange": TrayExchange,
    "proposal_21_separate_nested_cups": SeparateCups,
    "proposal_03_pliers_nut": PliersNut,
    "fold_phone": FoldPhone,
    "assemble_desktop_gpu": DesktopGPU,
    "open_laptop": OpenLaptop,
    "tray_carry": TrayCarry,
    "solve_hanoi": SolveHanoi,
    "sop_qc_packaging": QCPackaging,
    "kettle_pour": KettlePour,
    "lift_basket": LiftBasket,
    "proposal_33_battery_gap": BatteryGap,
    "operate_scissors": OperateScissors,
    "rotate_tube_cap": RotateTubeCap,
}
