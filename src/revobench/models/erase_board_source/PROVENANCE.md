# Mini chalkboard and whiteboard eraser

Bench2Dex supplies these files in the [object asset dataset](https://modelscope.cn/datasets/Bench2Dex/Bench2Dex) linked from the [Bench2Dex project](https://github.com/Bench2Dex/Bench2Dex#-download-assets-and-checkpoints). The publisher lists the dataset under the [Apache License 2.0](../../../../LICENSE) in its [ModelScope metadata](https://modelscope.cn/api/v1/datasets/Bench2Dex/Bench2Dex). Original component terms still apply. The two binary sources here are unchanged.

The SHA-256 values match both the ModelScope file listings (GLB revision `6bea603e8d3485fb922a8e08c4841ee85b68a9a1`) and the [pinned Hugging Face mirror](https://huggingface.co/datasets/Bench2Dex/Assets/tree/bf65215f844d1fca30750e4cc70d7266650abf0a/Objects). The mass values come from each object's `config.yaml` at revision `b943e16df7c07105ab86ae08595c89681c42fed5`.

| Source | SHA-256 | Mass |
| --- | --- | --- |
| [219_mini-chalkboard/base0.glb](https://modelscope.cn/api/v1/datasets/Bench2Dex/Bench2Dex/repo/tree?Revision=master&Root=Objects/219_mini-chalkboard) | `3ed48d4da7a559813502ec78d1e798cdf291cd671615ab7b02baa556eb38947a` | 350 g |
| [217_whiteboard-eraser/base0.glb](https://modelscope.cn/api/v1/datasets/Bench2Dex/Bench2Dex/repo/tree?Revision=master&Root=Objects/217_whiteboard-eraser) | `e833d4f786fa24dda67011dbfc4ef31e223376f8955733db25393bb2542119d9` | 60 g |

RevoBench extracts the base colour textures as PNG files and transforms the original triangles into metres with Z up. The display and collision USD layers use the same transformed geometry. PhysX computes convex decompositions for the two free rigid bodies. The virtual target is defined only in the evaluator.
