"""Brace the frame, fold the two temples in order and pinch the stack into its case."""

from functools import lru_cache

import numpy as np
from pxr import Gf, UsdGeom
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .motion import forward, joint_spline, reach
from .tabletop.safety import (
    reporting_links,
    require,
    verify_hand_posture,
    verify_motion,
)

HZ = 480
SUBSTEPS = 8
PARTS = ("body_8", "leg2_6", "leg1_7")  # frame, inner (left), outer (right)
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "little")

# Offline IK knots in joint_names order (radians). The thumb pad faces the lens
# rim. The index and middle pads follow points 55 and 27 mm from the hinge.
# Each side starts open, then follows the temple from 88/87 degrees to zero.
# The final two poses put the right thumb at the bridge and three pads across
# the outer temple. These are robot drive targets only. Both hinges are free.
# fmt: off
LEFT = np.array([
    [1.36572232134079, -1.77722000325621, -1.23386496767175, -1.45948578110394, 0.58093536384995, 1.02014969377945, 0.25488521336204,
     1.76603534973844, 1.41970002466647, 0.05459194610343, 0.10378056195582, 0.55678491402672, -0.16650000214521, 1.04178055819540,
     0.03484646808702, -0.01381080524037, -0.34109997748791, 1.12184966989995, 0.55025953095784, -0.28688942257229, -0.27101862718509,
     0.75116508527372, 1.21022228004894, -0.10932137475849, -0.33101862718509, 0.89116508527372, 1.21022228004894, 0.02067862524151],
    [1.33742263940075, -1.77748370808215, -1.23597187902342, -1.44700780149401, 0.59827422324575, 1.03919982835639, 0.17649562771760,
     1.77617613140444, 1.41970002650934, 0.19700767489363, 0.12177584176347, 0.46516609407404, -0.16650000214577, 1.05313494234296,
     0.02820319900763, -0.04434320805190, -0.34109997746254, 1.14973010169539, 0.52826398574346, -0.31399995540861, -0.27257409226041,
     0.74633315629643, 1.20566492708074, -0.11111551902595, -0.33257409226041, 0.88633315629643, 1.20566492708074, 0.01888448097405],
    [1.31425359335796, -1.77725794277117, -1.23889958821913, -1.42519274427985, 0.67357605214715, 1.03919982908054, 0.08478091721286,
     1.79068831047011, 1.41970002574331, 0.15515758371332, 0.15586419929209, 0.52062377161517, -0.16650000214561, 1.09804112416402,
     0.03541105184082, -0.02935525815256, -0.34109997483637, 1.12832761936852, 0.60487946529163, -0.28655921217377, -0.27084521840481,
     0.75376127124504, 1.21298190657203, -0.10822456500262, -0.33084521840481, 0.89376127124504, 1.21298190657203, 0.02177543499738],
    [1.27808534910458, -1.73650454521419, -1.19707092650164, -1.40262212320695, 0.72882661747823, 1.03919982905079, -0.01751471881082,
     1.79318812562255, 1.41970002651097, 0.09348883023944, 0.22571108943773, 0.58357158013031, -0.16650000214575, 1.13834631906137,
     0.04724025146008, 0.01963245167084, -0.34109997749137, 1.12585548438915, 0.66153858147466, -0.24272014847119, -0.27077237717407,
     0.75772646688750, 1.21962787288395, -0.10560140653610, -0.33077237717407, 0.89772646688750, 1.21962787288395, 0.02439859346390],
    [1.23297722962565, -1.67718856322708, -1.12963272591681, -1.38565327033659, 0.77355228501288, 1.03919982797373, -0.13326126910006,
     1.79150717334170, 1.41970002651181, 0.04734865754230, 0.30685884143471, 0.63530995466227, -0.16650000214576, 1.16184082187033,
     0.06049511559302, 0.07762825046343, -0.34109997749088, 1.11927360630201, 0.71188195237178, -0.20232817663866, -0.27716035376114,
     0.74793352283628, 1.22382734065975, -0.10370088583321, -0.33716035376114, 0.88793352283628, 1.22382734065975, 0.02629911416679],
    [1.18014498249526, -1.61472634098913, -1.05174317728702, -1.37240258220893, 0.79745028215096, 1.03857449322282, -0.24504860676142,
     1.79146474375415, 1.41970002643549, 0.03272749681954, 0.37244187539405, 0.65081660946278, -0.16650000214577, 1.18816876521281,
     0.06822415483967, 0.11895941580929, -0.34109997749329, 1.12151894065442, 0.73367342331778, -0.17560957217438, -0.30527566868512,
     0.70531395458852, 1.24358677232487, -0.09472795015821, -0.36527566868512, 0.84531395458852, 1.24358677232487, 0.03527204984179],
    [1.13228348585305, -1.55505393180347, -0.97135744715764, -1.36803887475782, 0.83141105508346, 1.01072082453167, -0.35432276691329,
     1.78446523813349, 1.41970002651184, 0.03532175136072, 0.42772519402722, 0.63886518964374, -0.16650000214577, 1.20728739143725,
     0.07927911730436, 0.16766961596575, -0.34109997749310, 1.13531462333345, 0.73227446836395, -0.16191806667796, -0.34900675291741,
     0.64219785969575, 1.25939629355335, -0.08744508237440, -0.40900675291741, 0.78219785969575, 1.25939629355335, 0.04255491762560],
    [1.09180441788903, -1.50295824542048, -0.89709507237160, -1.37318833871185, 0.86248708082897, 0.96777060241571, -0.44613874463474,
     1.77720424969176, 1.41970002590309, 0.05444447600914, 0.48370160761375, 0.59728089549646, -0.16650000214571, 1.22172810211130,
     0.09018783447597, 0.21455879935262, -0.34109995925377, 1.13715321049429, 0.73435067089565, -0.14942748147363, -0.39126559080875,
     0.58304634451589, 1.25485720169939, -0.08911173064216, -0.45126559080875, 0.72304634451589, 1.25485720169939, 0.04088826935784],
    [1.05927230730127, -1.45878836196407, -0.83253061034055, -1.38685841838447, 0.89176127409541, 0.92437508514760, -0.52143945224577,
     1.74145605077374, 1.37210407856483, 0.09187448731745, 0.53305384827362, 0.53115032760597, -0.12624898264963, 1.23422825501488,
     0.09912180055385, 0.25294103882565, -0.28422198632519, 1.13659003791082, 0.73462085090234, -0.13941149607493, -0.41852549538544,
     0.54601631019447, 1.24274262463979, -0.09418406123902, -0.47852549538544, 0.68601631019447, 1.24274262463979, 0.03581593876098],
    [1.03371661588063, -1.42134042347905, -0.77727718511546, -1.40517971703176, 0.91953343772300, 0.88285538001338, -0.58004352027033,
     1.69465317141579, 1.32252941865362, 0.14072161555654, 0.57438025992783, 0.45027909363871, -0.06420955464527, 1.24888368241171,
     0.10911671073562, 0.28498447923254, -0.20041111350532, 1.13978634206401, 0.73009878248002, -0.13113956705282, -0.42829997174346,
     0.52145466837946, 1.23165894937222, -0.09882727954386, -0.48829997174346, 0.66145466837946, 1.23165894937222, 0.03117272045614],
    [1.01876632770719, -1.39984041524223, -0.74516266435390, -1.41773118696442, 0.93725918683329, 0.85695983763455, -0.61165008317252,
     1.65777701329324, 1.28790445146980, 0.17555505673605, 0.60192957132020, 0.37534704964249, -0.02167611107680, 1.24842148469195,
     0.11270972283403, 0.30958524791485, -0.14683058839777, 1.13931154396712, 0.72257141864044, -0.12560757276316, -0.42829999320595,
     0.50990374945086, 1.22619724307079, -0.10068994572906, -0.48829999320595, 0.64990374945086, 1.22619724307079, 0.02931005427094],
    [1.01186563352142, -1.38730577271835, -0.72715598033670, -1.42749051913079, 0.94853949967581, 0.84372602510275, -0.62805431713089,
     1.63253546950974, 1.26785048988733, 0.20083341651262, 0.62410544116855, 0.31339036720016, 0.00894683638994, 1.24609576373751,
     0.11391873270499, 0.32723447971376, -0.10919848671050, 1.13523011177042, 0.71981992155797, -0.12147224247862, -0.42829999327660,
     0.49479047267544, 1.21989524938579, -0.10123421999894, -0.48829999327660, 0.63479047267544, 1.21989524938579, 0.02876578000106],
    [1.00979601668452, -1.38066416562424, -0.71815791243661, -1.43398649178443, 0.95475561550765, 0.83798449697625, -0.63478666760189,
     1.61981209268274, 1.25981968607287, 0.21560088065546, 0.63690354960328, 0.27984583275186, 0.02759336498131, 1.24728057343119,
     0.11492721809919, 0.33595649269146, -0.08647572255188, 1.13220684353615, 0.72041886698383, -0.11808385718346, -0.42829999327660,
     0.48351236914458, 1.21519192960179, -0.10123421999674, -0.48829999327660, 0.62351236914458, 1.21519192960179, 0.02876578000326],
])

RIGHT = np.array([
    [1.36895485316168, -1.77726046680100, -1.23501865928481, -1.45897951137048, 0.56396046059294, 1.01421758494596, 0.27520598157030,
     1.76285918173846, 1.41969992839252, 0.04439111041818, 0.09647077874371, 0.55927525099397, -0.16650000210345, 1.02623559743410,
     0.04305537748665, 0.00489894738173, -0.34109202205270, 1.12764053760536, 0.55558206596117, -0.27990590370823, -0.26698769275259,
     0.75950914568544, 1.21288299351050, -0.10726179527644, -0.32698769275259, 0.89950914568544, 1.21288299351050, 0.02273820472356],
    [1.33907588945323, -1.77746345343049, -1.23602564752577, -1.44645408263376, 0.57963531588359, 1.03919982910148, 0.19786915055404,
     1.77165031629755, 1.41970002651215, 0.18838729790229, 0.11492067623408, 0.46778105246786, -0.16650000214577, 1.03553157208938,
     0.04062334098341, -0.01898663309568, -0.34109997749328, 1.15860750277059, 0.53406802041826, -0.31399864850263, -0.26861758060765,
     0.75375771348482, 1.20724348075331, -0.10947476166103, -0.32861758060765, 0.89375771348482, 1.20724348075331, 0.02052523833897],
    [1.31939983181633, -1.77724019254811, -1.23849133590737, -1.42783619544201, 0.64402552052560, 1.03919910078013, 0.11942600757671,
     1.78533281946148, 1.41966171029288, 0.15166286730694, 0.14514370247591, 0.51644072836335, -0.16649990114038, 1.07234707400120,
     0.04901055783007, -0.00671799236210, -0.33827899569846, 1.13906431831557, 0.58903199124330, -0.27770401352950, -0.26726588445714,
     0.75988970556265, 1.21231747817262, -0.10680453221279, -0.32726588445714, 0.89988970556265, 1.21231747817262, 0.02319546778721],
    [1.28129979426804, -1.73111580733770, -1.19405773711073, -1.40353581820369, 0.68389890296644, 1.03919982791999, 0.02676738915930,
     1.78660095656737, 1.41970002643033, 0.07503385100769, 0.22294631788887, 0.58070687499574, -0.16650000196454, 1.12759584671394,
     0.05383913769523, 0.02552103802144, -0.34109997469218, 1.15128833859224, 0.63305894269678, -0.23715715199264, -0.26547070098635,
     0.76835503963268, 1.22301351863438, -0.10344232630647, -0.32547070098635, 0.90835503963268, 1.22301351863438, 0.02655767369353],
    [1.23513633462049, -1.66679588495799, -1.12311887210661, -1.38710823113741, 0.71901673915836, 1.03919982903603, -0.08445977485579,
     1.78401217137938, 1.41970002651062, 0.02021181298319, 0.31312738452070, 0.63384384348477, -0.16650000214497, 1.15088783533846,
     0.06699236134594, 0.08308506030299, -0.34109997749320, 1.14728830086743, 0.68038536299577, -0.20106854832834, -0.26962443378107,
     0.76161555261114, 1.22506866954127, -0.10242257560921, -0.32962443378107, 0.90161555261114, 1.22506866954127, 0.02757742439079],
    [1.18106995797324, -1.60843156527893, -1.04329834719976, -1.36919204732387, 0.75737238348290, 1.03919980291515, -0.19682210435664,
     1.78460819376815, 1.41970002635079, -0.00869238219787, 0.38714431291227, 0.65950341043080, -0.16650000214577, 1.17600557702875,
     0.07810694334986, 0.13376624302841, -0.34109997749326, 1.15221040479184, 0.70470182082909, -0.17353756479126, -0.28823656810375,
     0.73150893013478, 1.23456022098156, -0.09791878081472, -0.34823656810375, 0.87150893013478, 1.23456022098156, 0.03208121918528],
    [1.12443711207488, -1.54631915639597, -0.95728835434157, -1.35941167028490, 0.78679468418551, 1.01848626538072, -0.31217894954613,
     1.77922850529596, 1.41970002651200, -0.01096330308879, 0.44108927056360, 0.65341428481060, -0.16650000213456, 1.19941634284136,
     0.08828012425632, 0.17997331261475, -0.34109997748249, 1.16949515317358, 0.70099969013547, -0.16084950889890, -0.32853184506036,
     0.67471163853196, 1.24909636619790, -0.09122327285216, -0.38853184506036, 0.81471163853196, 1.24909636619790, 0.03877672714784],
    [1.07868885667185, -1.49338442566882, -0.87883737232990, -1.36107238446868, 0.81837233637669, 0.97635037076416, -0.40943516828436,
     1.77223958205914, 1.41970002450064, 0.00181426569480, 0.49843525043387, 0.61890477290749, -0.16650000151051, 1.21701075060149,
     0.09810561418569, 0.22404052108612, -0.33946322570533, 1.17646808385646, 0.69842352842178, -0.14865527998340, -0.37588954091153,
     0.60886291261728, 1.24864300362322, -0.09116947437747, -0.43588954091153, 0.74886291261728, 1.24864300362322, 0.03883052562253],
    [1.04285307535753, -1.45100523989215, -0.81390063909421, -1.37133810513601, 0.84634780919919, 0.93608786372741, -0.48769367143861,
     1.74228598496964, 1.37985264356244, 0.03302490286908, 0.55068850598520, 0.56053169779538, -0.11590026189972, 1.23342214985809,
     0.10516438019918, 0.25758531682477, -0.27065570847175, 1.17986237154057, 0.69624789840611, -0.13940981594495, -0.40687276884262,
     0.56889035390853, 1.23762258589005, -0.09579863725632, -0.46687276884262, 0.70889035390853, 1.23762258589005, 0.03420136274368],
    [1.01442656722437, -1.41497987167324, -0.75802519028146, -1.38689694036851, 0.87240258084635, 0.89500496430954, -0.54889380102526,
     1.70079347388848, 1.32912186746308, 0.07535961134574, 0.59603065140003, 0.48704243864284, -0.05165182403255, 1.25038817418650,
     0.11325862895372, 0.28563820471566, -0.18415369095385, 1.18473139924824, 0.69042168392511, -0.13163927345180, -0.42718837026295,
     0.54159506596935, 1.22558744229910, -0.10085174012937, -0.48718837026295, 0.68159506596935, 1.22558744229910, 0.02914825987063],
    [0.99783531046752, -1.39440850560394, -0.72565105846333, -1.39784771497506, 0.88912578293790, 0.86930099635409, -0.58213271002895,
     1.66705281850856, 1.29322909799156, 0.10537585251775, 0.62714257376298, 0.41680181887480, -0.00848179274856, 1.25203247827587,
     0.11544836661290, 0.30695836951345, -0.12948443565399, 1.18561586178908, 0.68180253050155, -0.12650667129431, -0.42829999317195,
     0.52578692287203, 1.21812143889650, -0.10365369264837, -0.48829999317195, 0.66578692287203, 1.21812143889650, 0.02634630735163],
    [0.98949795110000, -1.38222741302597, -0.70708027844525, -1.40647011579200, 0.89963531799687, 0.85502144686668, -0.59974842738549,
     1.64384432403362, 1.27128590475961, 0.12695356331456, 0.65178596535797, 0.35873645858602, 0.02081077582571, 1.25112175129403,
     0.11560159791948, 0.32256465289384, -0.09309017371837, 1.18295754421457, 0.67777052064961, -0.12269644434564, -0.42829999327660,
     0.51227536225056, 1.21266083473494, -0.10403534137456, -0.48829999327660, 0.65227536225056, 1.21266083473494, 0.02596465862544],
    [0.98687888070889, -1.37605753894465, -0.69835732199887, -1.41233812908837, 0.90519832218658, 0.84948972059753, -0.60711385848762,
     1.63224602991458, 1.26264078059140, 0.13976915844980, 0.66636927622145, 0.32694729116391, 0.03986881571615, 1.25332170318136,
     0.11580758165315, 0.32975959583228, -0.07028896950228, 1.18043011242433, 0.67841611463638, -0.12062627849924, -0.42829999327660,
     0.49884469556735, 1.20721591931657, -0.10403534135444, -0.48829999327660, 0.63884469556735, 1.20721591931657, 0.02596465864556],
])

BRIDGE = np.array([
    [0.97810432854592, -1.44730739966527, -0.66774115965046, -1.37751131998269, 0.88872718946045, 0.84224044950842, -0.56792374057393,
     1.61701017837110, 1.28676485296070, 0.12229263253628, 0.58721439446859, 0.35184146843217, 0.08922900779871, 1.14718218527493,
     0.07124733784787, 0.43439674555076, 0.04070256342977, 0.94312377749835, 0.85546329624770, -0.09579813998046, -0.01916306399646,
     0.82438975629794, 0.99320521243149, -0.06523425081522, -0.29586724545461, 0.52380733392130, 0.86457024945506, 0.15999999999464],
    [0.97722030643089, -1.44398141481746, -0.66671752827009, -1.38542622651099, 0.88485553066734, 0.85180206171983, -0.58945973102243,
     1.60424424417716, 1.29272265124367, 0.30799077556300, 0.61797627133429, 0.28753620805129, 0.09552706793835, 1.16252966996999,
     0.07712594987508, 0.40250892849826, 0.03828372046981, 0.99259766237452, 0.85938120499945, -0.10730146847476, -0.02694306620290,
     0.88185714669973, 1.00457611691144, -0.07115691893831, -0.29589706670024, 0.57377644312507, 0.86455849371432, 0.15999999999166],
])
# fmt: on


def ease(ticks):
    t = np.arange(1, ticks + 1) / ticks
    return t**3 * (10 + t * (6 * t - 15))


def fold_path(home, side):
    """Each thumb counters the opposite hand's sweep before clearing the stack."""
    knots = (LEFT, RIGHT)[side]
    angles = np.array([88 - side, 80, 70, 60, 50, 40, 30, 20, 10, 5, 2, 0])
    sweep = CubicSpline(-angles, knots[1:])
    hover = knots[0].copy()
    hover[:7] += [0, 0.04, -0.04, -0.208, 0, -0.02, 0]
    inner = np.tile(knots[1], (85, 1))
    if side == 0:
        inner = sweep(-angles[0] * (1 - ease(85)))
        loosen = inner[-1].copy()
        loosen[[9, 13, 17]] -= [0.072, 0.085, 0.08]
        clear = loosen.copy()
        clear[:7] += [0, 0.04, -0.07, -0.116, 0, -0.02, 0]
        outer = np.vstack(
            (
                np.tile(inner[-1], (40, 1)),
                joint_spline(inner[-1], (10, loosen), (24, clear)),
                np.tile(clear, (14, 1)),
            )
        )
    else:
        outer = sweep(-angles[0] * (1 - ease(88)))

    phases = {
        "Reach": joint_spline(home, (100, hover)),
        "Approach": joint_spline(hover, (48, knots[0])),
        "Contact": joint_spline(knots[0], (30, knots[1])),
        "Stabilize": np.tile(knots[1], (8, 1)),
        "Inner": inner,
        "Brace": np.tile(inner[-1], (12, 1)),
        "Outer": outer,
        "Stack": np.tile(outer[-1], (14, 1)),
    }
    q = np.vstack(list(phases.values()))
    # Small MCP adjustments follow the rocking frame as each ear tip lifts.
    ticks = [
        148,
        178,
        186,
        207,
        225,
        240,
        255,
        271,
        283,
        305,
        323,
        333,
        345,
        360,
        371,
        385,
    ]
    # fmt: off
    corrections = (
        [[0,3,3,-8,-21,-18,0,12,12,14,13,0,0,0,0,0],
         [0,10,10,10,7,4,4,8,8,8,8,0,0,0,0,0],
         [0,13,13,13,16,18,15,9,9,9,9,0,0,0,0,0]],
        [[0,9,9,13,16,18,19,16,16,9,0,0,6,14,16,16],
         [0,16,16,16,16,16,16,16,16,8,0,0,4,8,13,13],
         [0,15,15,15,15,15,15,15,15,10,9,6,4,6,9,9]],
    )
    # fmt: on
    for joint, offset in zip((9, 13, 17), corrections[side]):
        q[:, joint] += np.interp(
            np.arange(1, len(q) + 1), ticks, np.array(offset) / 1000
        )
    return [label for label, rows in phases.items() for _ in rows], q


def transport(sim, start, ticks, translation, pitch=0, yaw=0):
    """Move the right palm about the lifted bridge with constant finger targets."""
    chain, axes, hand = sim.arms[1]
    home = sim.home[1, :7]
    bounds = sim.bounds[1, :7].T
    seed = start[:7]
    palm = forward(chain, axes, seed - home)[-1] @ hand
    pivot = np.array([0, 0.314, 0.902])

    def residual(q):
        arm = forward(chain, axes, q - home)
        tip = arm[-1] @ hand
        turn = Rotation.from_matrix(goal[:3, :3].T @ tip[:3, :3]).as_rotvec()
        return np.r_[
            10000 * (tip[:3, 3] - goal[:3, 3]),
            1000 * turn,
            3 * (arm[3, 2, 3] - 1.035),
            q - seed,
        ]

    for t in ease(ticks):
        rot = Rotation.from_euler("XZ", [pitch * t, yaw * t], degrees=True).as_matrix()
        goal = palm.copy()
        goal[:3, :3] = rot @ palm[:3, :3]
        goal[:3, 3] = pivot + translation * t + rot @ (palm[:3, 3] - pivot)
        current = chain.copy()
        current[:, :3, :3] = (
            chain[:, :3, :3]
            @ Rotation.from_rotvec(axes * (seed - home)[:, None]).as_matrix()
        )
        delta = reach(current, axes, hand, *(bounds - seed), goal)
        if delta is None:
            # At the wrist limit, redistribute the motion over the other joints.
            solution = least_squares(residual, seed, bounds=tuple(bounds), max_nfev=200)
            require(
                np.linalg.norm(solution.fun[:6]) < 0.02, "Unreachable glasses transfer"
            )
            seed = solution.x
        else:
            seed = seed + delta
        yield np.r_[seed, start[7:]]


def store_path(sim):
    left, right = sim.target
    assist = joint_spline(left, (55, sim.home[0] * 0.54 + left * 0.46))
    relax = right.copy()
    relax[[9, 13, 17]] -= [0.084, 0.06, 0.035]
    opened, grip = BRIDGE
    rows = [
        ("Loosen", joint_spline(right, (19, relax))),
        ("Center", joint_spline(relax, (30, opened))),
        ("Clamp", joint_spline(opened, (50, grip))),
        ("Grip", [grip] * 8),
    ]
    for label, ticks, delta, pitch, yaw in (
        ("Lift", 52, [0, 0, 0.055], 0, 0),
        ("Carry", 90, [0, -0.194, 0], 0, 0),
        ("Lower", 60, [0, 0, -0.0505], -8, -4),
    ):
        rows.append(
            (
                label,
                list(
                    transport(sim, rows[-1][1][-1], ticks, np.array(delta), pitch, yaw)
                ),
            )
        )
    seated = rows[-1][1][-1]
    release = np.r_[seated[:7], opened[7:]]
    release[[13, 17, 21, 25]] -= [0.18, 0.19, 0.18, 0.17]
    clear = list(transport(sim, release, 42, np.array([0, 0, 0.064])))
    rows.extend(
        [
            ("Seat", [seated] * 10),
            ("Release", joint_spline(seated, (31, release))),
            ("Clear", clear),
        ]
    )
    i = 0
    for label, path in rows:
        for q in path:
            yield label, np.stack((assist[min(i, len(assist) - 1)], q))
            i += 1
    for q in joint_spline(np.stack((assist[-1], clear[-1])), (123, sim.home)):
        yield "Return", q
    for _ in range(2 * HZ // SUBSTEPS):
        yield "Rest", sim.home


def fold_plan(home):
    labels, left = fold_path(home[0], 0)
    _, right = fold_path(home[1], 1)
    return zip(labels, np.stack((left, right), axis=1), strict=True)


def hull(stage, path):
    """The hull vertices preserve the extrema of the actual mesh in every direction."""
    points = np.vstack(
        [
            np.asarray(p.GetAttribute("points").Get())
            for p in stage.GetPrimAtPath(path).GetChildren()
            if p.IsA(UsdGeom.Mesh)
        ]
    )
    return points[ConvexHull(points).vertices]


def verify_folding(labels, angles, pads):
    inner, outer = labels == "Inner", labels == "Outer"
    require(inner.any() and outer.any(), "Missing temple sweep")
    require(np.all(abs(angles[0]) > 1.4), "Temples did not start open")
    require(
        abs(angles[inner][-1, 0]) < 0.1 and np.all(abs(angles[inner, 1]) > 1.3),
        "Fold the inner temple first",
    )
    require(
        np.max(abs(angles[outer, 0])) < 0.1 and np.max(abs(angles[-1])) < 0.05,
        "Temples did not stack",
    )
    # The stationary thumb must brace the frame while the opposite fingers
    # actually load the moving temple. It lets go before the pads would cross.
    counts = []
    for side, phase in enumerate((inner, outer)):
        brace = pads[phase, 1 - side, 0, 0]
        push = pads[phase, side, 1:3, side + 1].sum(axis=1)
        both = np.count_nonzero((brace > 0.001) & (push > 0.001))
        require(
            both >= HZ // 4, f"Missing opposing thumb support for {PARTS[side + 1]}"
        )
        counts.append(both)
    return {"braced_fold_steps": counts}


def verify_transfer(labels, poses, angles, pads, desk, lining, clearance, proximity):
    """Test every physical sample, including the transitions into and out of carry."""
    lift = labels == "Lift"
    carry = labels == "Carry"
    seat = labels == "Seat"
    require(lift.any() and carry.any() and seat.any(), "Incomplete transfer")
    # Include initial vertical take-off. Once all three meshes have left the desk,
    # no body may touch it again. Lateral travel before take-off is also bounded.
    start = np.flatnonzero(lift)[0]
    require(not desk[start:, 1:].any(), "A folded temple touched the table during lift")
    free = np.flatnonzero(lift & (clearance.min(axis=1) > 0))
    require(
        free.size > 0 and free[0] < np.flatnonzero(carry)[0], "Failed to lift all parts"
    )
    first = free[0]
    travel = poses[start : first + 1, 0, :2] - poses[start, 0, :2]
    require(np.linalg.norm(travel, axis=1).max() < 0.002, "Glasses dragged before lift")
    for i, name in enumerate(PARTS):
        require(not desk[first:, i].any(), f"{name} touched the table after lift")
        require(np.all(clearance[first:, i] > 0), f"{name} failed to clear the table")
        require(np.min(clearance[carry, i]) > 0.04, f"{name} too low over case rim")
        # A separating pair can still report points without overlap or impulse
        # until it leaves the two 0.25 mm contact offsets. Even these reports
        # must cease during vertical lift, before any horizontal transfer.
        clear = np.flatnonzero(lift & (clearance[:, i] > 0.0005))
        require(
            clear.size and not proximity[clear[0] :, i].any(),
            f"{name} remained within the table contact offset",
        )
    require(
        np.max(abs(angles[start:])) < 0.1, "Temple opened during transfer or release"
    )
    pinch = np.isin(labels, ("Grip", "Lift", "Carry", "Lower", "Seat"))
    grip = pads[pinch, 1]
    loads = np.column_stack((grip[:, 0, 0], grip[:, 1:4, 2]))
    require(np.all(loads > 0.1), "Lost thumb or finger pressure on folded stack")
    require(not pads[pinch, 0].any(), "Left hand still supporting the glasses")
    require(np.all(lining[seat] > 0.001), "Released before seating on lining")
    return {
        "lift_off_step": int(first) + 1,
        "carry_steps": int(carry.sum()),
        "carry_clearance_mm": dict(
            zip(PARTS, (clearance[carry].min(axis=0) * 1000).tolist())
        ),
        "table_contacts_after_lift": dict(
            zip(PARTS, desk[first:].sum(axis=0).tolist())
        ),
        "carry_table_reports": dict(zip(PARTS, proximity[carry].sum(axis=0).tolist())),
        "clamp_min_n": dict(zip(DIGITS[:4], loads.min(axis=0).tolist())),
    }


def verify_rest(poses, angles, touching, lining, vertices):
    n = 2 * HZ
    require(len(poses) >= n, "Insufficient release time")
    require(not touching[-n:].any(), "Hand contact after release")
    require(np.all(lining[-n:] > 0.01), "Missing continuous support from case lining")
    require(np.max(abs(angles[-n:])) < 0.05, "Glasses reopened in case")
    seated = poses[-n:]
    span = np.linalg.norm(np.ptp(seated[:, :, :3], axis=0), axis=1)
    require(np.all(span < 0.002), "Glasses or case still moving")
    case = seated[:, 3]
    basis = Rotation.from_quat(case[:, 3:]).as_matrix()
    for i, points in enumerate(vertices):
        part = seated[:, i]
        rot = Rotation.from_quat(part[:, 3:])
        require(
            np.max((rot[0].inv() * rot).magnitude()) < np.deg2rad(1),
            "Glasses still rotating",
        )
        # Test the entire folded silhouette in the moving case's local frame.
        xyz = (
            points @ rot.as_matrix().transpose(0, 2, 1)
            + (part[:, :3] - case[:, :3])[:, None, :]
        )
        local = xyz @ basis
        require(
            np.all(abs(local[:, :, :2]) < [0.101, 0.052])
            and local[:, :, 2].min() > 0.0025,
            f"{PARTS[i]} outside case lining",
        )
    return {"released_seconds": n / HZ, "rest_span_mm": (span * 1000).tolist()}


@lru_cache(maxsize=256)
def decode(actor, collider):
    from pxr import PhysicsSchemaTools

    name = PhysicsSchemaTools.intToSdfPath(actor).name
    shape = str(PhysicsSchemaTools.intToSdfPath(collider))
    return name, shape


class DeskGlasses:
    robot = "tabletop_revotron"
    actions = ("Fold Temples", "Store Glasses")
    targets = ("Both temples", "frame")

    def __init__(self, sim):
        from pxr import UsdUtils

        from .physics import STEP

        require(STEP == 1 / HZ and sim.ids.size == 56, "Unexpected physics setup")
        self.sim = sim
        self.robot_links = reporting_links(sim)
        require(len(self.robot_links) == 66, "Incomplete robot reporting")
        stage = UsdUtils.StageCache.Get().Find(sim.sid)
        self.vertices = [hull(stage, "/glasses/" + name) for name in PARTS]
        self.table = hull(stage, "/Table")[:, 2].max()
        for path in ["/glasses/" + name for name in PARTS] + ["/Case", "/Table"]:
            prim = stage.GetPrimAtPath(path)
            require(
                "PhysxContactReportAPI" in prim.GetAppliedSchemas()
                and prim.GetAttribute("physxContactReport:threshold").Get() == 0,
                "Missing contact reports for " + path,
            )
        self.obj = sim.view.create_articulation_view("/glasses/body_8")
        require(
            tuple(self.obj.shared_metatype.link_names) == PARTS,
            "Unexpected glasses link order",
        )
        self.box = sim.view.create_rigid_body_view("/Case")
        root = sim.stage.GetPrimAtPath("/World/Objects/object_0_glasses")
        self.origin = np.array(root.GetAttribute("xformOp:translate").Get())
        self.scale = np.array(root.GetAttribute("xformOp:scale").Get())
        self.parts = [root.GetChild("Model").GetChild(n) for n in PARTS]
        self.case_prim = sim.stage.GetPrimAtPath("/World/Case")
        self.elbows = [sim.meta.link_names.index("Link4_" + s) for s in "LR"]
        self.palms = [sim.meta.link_names.index(s + "_hand_base_link") for s in SIDES]
        self.max_elbow = 0
        self.depths = {}
        self.drive = np.empty((1, 56), np.float32)
        self.instances = np.zeros(1, np.int32)
        self.labels, self.poses, self.angles, self.hands = [], [], [], []
        self.desk, self.touching, self.pads, self.lining = [], [], [], []
        self.proximity = []
        self.result = {}
        self.next_action = 0

    def show(self):
        from .physics import show_pose

        show_pose(self.case_prim, self.box.get_transforms()[0])
        for part, pose in zip(self.parts, self.obj.get_link_transforms()[0]):
            xyz = (pose[:3] - self.origin) / self.scale
            angles = Rotation.from_quat(pose[3:]).as_euler("xyz", degrees=True)
            part.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*xyz.tolist()))
            part.GetAttribute("xformOp:rotateXYZ").Set(Gf.Vec3f(*angles.tolist()))

    def before_step(self):
        if self.part:
            self.sample()
        self.part += 1
        q = self.previous + (self.sim.target - self.previous) * (self.part / SUBSTEPS)
        self.drive[0, self.sim.ids] = q
        self.sim.hand.set_dof_position_targets(self.drive, self.instances)

    def sample(self):
        """Read every fetch_results, including the eighth substep of each tick."""
        sim = self.sim
        require(sim.clock == len(self.labels) + 1, "Skipped a physics substep")
        self.labels.append(self.label)
        links = sim.hand.get_link_transforms()[0]
        self.max_elbow = max(self.max_elbow, float(links[self.elbows, 2].max()))
        self.hands.append(links[self.palms, 3:])
        self.poses.append(
            np.vstack((self.obj.get_link_transforms()[0], self.box.get_transforms()[0]))
        )
        self.angles.append(self.obj.get_dof_positions()[0].copy())
        desk = np.zeros(3, bool)
        proximity = np.zeros(3, bool)
        pads = np.zeros((2, 5, 3))
        touching = False
        lining = 0.0
        heads, data = sim.sim.get_contact_report()
        for h in heads:
            if not h.num_contact_data:
                continue
            a, ca = decode(h.actor0, h.collider0)
            b, cb = decode(h.actor1, h.collider1)
            if a in PARTS:
                a, b, ca, cb = b, a, cb, ca
            if a == "Table" and b in PARTS:
                proximity[PARTS.index(b)] = True
            kind = (
                "soft"
                if "_DIP_rubber_link/" in ca or "_DIP_rubber_link/" in cb
                else "rigid"
            )
            key = a, b, kind
            start = h.contact_data_offset
            for j in range(start, start + h.num_contact_data):
                c = data[j]
                force = abs(sum(c.impulse[k] * c.normal[k] for k in range(3))) * HZ
                depth = -1000 * c.separation
                if force < 1e-6 and depth <= 0:
                    continue
                self.depths[key] = max(self.depths.get(key, 0.0), depth)
                if b not in PARTS:
                    continue
                i = PARTS.index(b)
                if a == "Table":
                    desk[i] = True
                elif ca == "/Case/lining":
                    lining += force
                elif a in self.robot_links:
                    touching = True
                    if kind == "soft":
                        side, digit, _ = a.split("_", 2)
                        pads[SIDES.index(side), DIGITS.index(digit), i] += force
        self.desk.append(desk)
        self.proximity.append(proximity)
        self.touching.append(touching)
        self.lining.append(lining)
        self.pads.append(pads)
        self.forces = pads.sum(axis=1).T

    def stored(self):
        pose = self.obj.get_root_transforms()[0]
        return (
            np.all(abs(pose[:3] - self.case - [0, 0, 0.019]) < [0.012, 0.014, 0.002])
            and Rotation.from_quat(pose[3:]).as_matrix()[2, 1] < -0.97
            and np.max(abs(self.obj.get_dof_positions()[0])) < 0.05
            and np.max(abs(self.obj.get_dof_velocities()[0])) < 0.15
            and self.forces.sum() == 0
        )

    def verify(self, index):
        self.result.update(
            verify_motion(
                self.max_elbow, self.depths, self.robot_links, worktops=("Table",)
            )
        )
        hands = np.asarray(self.hands)
        for i, side in enumerate(SIDES):
            self.result[side] = verify_hand_posture(hands[:, i], side)
            web_z = Rotation.from_quat(hands[:, i]).as_matrix()[:, 2, 1] * (2 * i - 1)
            require(np.all(web_z > 0), f"Inverted {side} thumb web")
            self.result[side]["min_web_z"] = float(web_z.min())
        labels = np.asarray(self.labels)
        angles = np.asarray(self.angles)
        pads = np.asarray(self.pads)
        if index == 0:
            self.result.update(verify_folding(labels, angles, pads))
            return
        poses = np.asarray(self.poses)
        lining = np.asarray(self.lining)
        clearance = np.empty((len(poses), 3))
        for i, points in enumerate(self.vertices):
            z = Rotation.from_quat(poses[:, i, 3:]).as_matrix()[:, 2, :]
            clearance[:, i] = (z @ points.T).min(axis=1) + poses[:, i, 2] - self.table
        self.result.update(
            verify_transfer(
                labels,
                poses,
                angles,
                pads,
                np.asarray(self.desk),
                lining,
                clearance,
                np.asarray(self.proximity),
            )
        )
        self.case = poses[-1, 3, :3]
        require(
            not np.asarray(self.touching)[labels == "Return"].any(),
            "Snagged glasses on return",
        )
        require(self.stored(), "Frame must rest folded inside the case")
        self.result.update(
            verify_rest(poses, angles, np.asarray(self.touching), lining, self.vertices)
        )

    def run(self, sim, index):
        require(
            sim is self.sim and index in (0, 1) and index == self.next_action,
            "Fold before storing",
        )
        path = fold_plan(sim.home) if index == 0 else store_path(sim)
        for self.label, q in path:
            self.previous = sim.target.copy()
            self.part = 0
            sim.step(np.clip(q, sim.bounds[..., 0], sim.bounds[..., 1]), self.label)
            self.sample()
            yield self.label
        self.verify(index)
        self.next_action += 1
