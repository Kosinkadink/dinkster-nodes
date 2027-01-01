# Core (`dinkster-core`)

Core holds the nodes most [Dinkster](https://github.com/Kosinkadink/Dinkster)
workflows start with: loading and patching models, encoding prompts, creating
and editing latents, and sampling. It is one of the seven default packs.

See the [repository guide](../../README.md) for setup and for how packs are
installed and updated. This guide describes the checkout.

## What it contains

| Namespace | Covers |
| --- | --- |
| `dinkster.conditioning` | Text, vision and audio encoding, conditioning math and areas, ControlNet and style models |
| `dinkster.latent` | Empty latents, batch, crop, composite and other latent operations, VAE encode and decode |
| `dinkster.models` | Checkpoint, diffusion model, CLIP, VAE and LoRA loaders and savers, model merging, patches such as FreeU and Torch Compile, hooks, context windows and device selection |
| `dinkster.sampling` | KSampler and custom sampling, guiders, schedulers, sigmas, noise and guidance patches |

The [manifest](../../packages/dinkster-nodes-core/dinkster-pack.toml) also ships the Sampler Custom, KSampler and
KSampler Advanced [blueprints](../../packages/dinkster-nodes-core/blueprints/), and removal notes for four
ComfyUI nodes that have no successor: `CheckpointLoader`, `DiffusersLoader`,
`ControlNetApply` and `PerpNeg`.

## Layout

The [manifest](../../packages/dinkster-nodes-core/dinkster-pack.toml) names `dinkster_core:NODES` as the node
collection. Source is grouped by namespace under
[src/dinkster_core](../../packages/dinkster-nodes-core/src/dinkster_core/), with tests in
[tests](../../packages/dinkster-nodes-core/tests/) and node names in [locales](../../packages/dinkster-nodes-core/locales/). `dinkster-pack.toml` is
the public boundary: `NODES` and `register_types` are host wiring, not a
Python API for other packs.

## Credits

Most Core nodes have a [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
counterpart.
The ComfyUI files behind them were first added by
[comfyanonymous](https://github.com/comfyanonymous), Jedrzej Kosinski,
[kijai](https://github.com/kijai) and fourteen other contributors.

Nodes from kijai's [KJNodes](https://github.com/kijai/ComfyUI-KJNodes), from
[Video Helper Suite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
by Austin Mroz, Jedrzej Kosinski, kijai and other contributors, and from
[city96](https://github.com/city96)'s [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)
also map onto Core nodes.

See [Credits](../../CREDITS.md) for source files, contributors and node mappings.
