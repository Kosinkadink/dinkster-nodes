# Model Families (`dinkster-model-families`)

Model Families holds the [Dinkster](https://github.com/Kosinkadink/Dinkster)
nodes that serve one model family each: its latents, conditioning, guides and
samplers. General loading and sampling nodes are in [Core](core.md).
It is one of the seven default packs.

See the [repository guide](../../README.md) for setup and for how packs are
installed and updated. This guide describes the checkout.

## What it contains

| Namespace | Covers |
| --- | --- |
| `dinkster.3d.models` | Trellis2, Pixal3D and TripoSplat |
| `dinkster.audio.models` | ACE-Step, Stable Audio, YuE2 and SheetSage2 |
| `dinkster.cosmos` | Cosmos and Cosmos Predict2 video latents |
| `dinkster.flux` | Flux, Flux 2, Kontext, USO and UltraTex |
| `dinkster.hidream` | HiDream, HiDream-O1 and SenseNova |
| `dinkster.hunyuan` | Hunyuan Image, Hunyuan Video and Hunyuan 3D |
| `dinkster.llm` | Text generation with media, model state and WeVisOne-VL detection |
| `dinkster.ltx` | LTXV and LTX2 video, audio, guides and keyframes |
| `dinkster.minimax` | MiniMax H3 video and MiniMax Music3 |
| `dinkster.misc.models` | Families with a few nodes each, such as Lumina 2, PixArt, Kandinsky 5, Chroma Radiance, Mochi and AR Video |
| `dinkster.qwen` | Qwen Image, Qwen Image Edit and the DiffSynth ControlNet |
| `dinkster.sd` | SD3, SDXL, Stable Cascade, GLIGEN, PhotoMaker and unCLIP |
| `dinkster.seedvr` | SeedVR2 pre- and post-processing, conditioning, and latent splitting and merging |
| `dinkster.void` | VOID inpaint conditioning, quadmask preprocessing, sampling and warped noise |
| `dinkster.wan` | Wan video, including Fun Control, camera, HuMo and SCAIL-2 |

The [manifest](../../packages/dinkster-nodes-model-families/dinkster-pack.toml) also ships the "Continue MiniMax H3 in
rounds" [template](../../packages/dinkster-nodes-model-families/templates/) and a removal note for `wanBlockSwap`.

## Layout

The [manifest](../../packages/dinkster-nodes-model-families/dinkster-pack.toml) names `dinkster_model_families:NODES` as the node
collection. Each family is a package under
[src/dinkster_model_families](../../packages/dinkster-nodes-model-families/src/dinkster_model_families/), with tests in
[tests](../../packages/dinkster-nodes-model-families/tests/) and node names in [locales](../../packages/dinkster-nodes-model-families/locales/). `dinkster-pack.toml` is
the public boundary: `NODES` and `register_types` are host wiring, not a
Python API for other packs.

## Credits

Most Model Families nodes have a [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
counterpart.
The ComfyUI files behind them were first added by
[comfyanonymous](https://github.com/comfyanonymous),
[kijai](https://github.com/kijai), [Talmaj](https://github.com/Talmaj),
rattus ([rattus128](https://github.com/rattus128)) and eleven other
contributors.

See [Credits](../../CREDITS.md) for source files, contributors and node mappings.
