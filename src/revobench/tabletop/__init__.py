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
}
