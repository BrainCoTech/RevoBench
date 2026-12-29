# Cup scrubbing assets

## Mug

The two source files come from the [Bench2Dex object asset dataset](https://modelscope.cn/datasets/Bench2Dex/Bench2Dex)
(listed under Apache-2.0 in its ModelScope metadata) via the pinned
[Bench2Dex/Assets](https://huggingface.co/datasets/Bench2Dex/Assets/tree/bf65215f844d1fca30750e4cc70d7266650abf0a/Objects/025_mug)
mirror at revision `bf65215f844d1fca30750e4cc70d7266650abf0a`. Original
component terms apply. The two source files are unchanged.

| Local file | Original path under Objects |
| --- | --- |
| `025_mug/textured.usd` | `025_mug/usd_decomposition_linux/textured.usd` |
| `025_mug/textures/texture_map.png` | `025_mug/texture_map.png` |

The builder checks both SHA-256 digests. The display and collision layers
share the scan, including the lip, handle and recessed lower bowl. The
350 g mass comes from `025_mug/usd_decomposition_linux/config.yaml`.

## Round brush

Run `python tools/build_daily_tabletop_scrub_cup_interior.py` to generate
the scene, object layers and `round_brush.png`. The brush is original
parametric geometry with a 20 mm straight grip, a 36 mm cylindrical
bristle envelope and an overall length of 205 mm. Each adjacent pair of
profile rings forms one closed convex frustum. The visible mesh and the MT
surface use the same rings without the internal caps. Tufts are represented
in bulk with a generated surface texture. Individual fibres do not bend.

The specified 64 g is an engineering estimate. The grip's approximately
38 cm³ of moulded material contributes 38 g at about 1 g/cm³. The core
and bristles contribute 26 g distributed through the remaining volume.
The builder integrates both distributions to compute the centre of mass
and principal moments. Both objects use static friction 0.95, dynamic
friction 0.85 and zero restitution. The robot and worktop retain the
Public settings.

The separate `daily_tabletop_scrub_cup_interior_motion.usdc` contains the
calibrated joint targets, normal force setpoints and differential arm
kinematics. Only the controller reads it. It contains no rigid bodies or
object transforms and is independent of the geometry build.
