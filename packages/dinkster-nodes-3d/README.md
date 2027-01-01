# 3D (`dinkster-3d`)

3D holds the [Dinkster](https://github.com/Kosinkadink/Dinkster) nodes for
meshes, Gaussian splats, cameras, texture baking and 3D files. Model-specific
3D generation, such as Trellis2, is in [Model Families](../dinkster-nodes-model-families/).
It is one of the seven default packs.

See the [repository guide](../../README.md) for setup and for how packs are
installed and updated. This guide describes the checkout.

## What it contains

| Namespace | Covers |
| --- | --- |
| `dinkster.3d` | Mesh loading, saving, decimation, remeshing, hole filling, welding and UV unwrapping; Gaussian splat merging, transforms, rendering and mesh extraction; cameras and orbits; normal, ambient occlusion and texture baking; 3D previews |

The [manifest](dinkster-pack.toml) also carries a removal note for ComfyUI's
`Preview3D`.

## Layout

The [manifest](dinkster-pack.toml) names `dinkster_3d:NODES` as the node
collection. Source is under [src/dinkster_3d](src/dinkster_3d/), with tests in
[tests](tests/) and node names in [locales](locales/). `dinkster-pack.toml` is
the public boundary: `NODES` and `register_types` are host wiring, not a
Python API for other packs.

## Credits

Most 3D nodes have a [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
counterpart.
The ComfyUI files behind them were first added by Terry Jia,
[kijai](https://github.com/kijai), [Talmaj](https://github.com/Talmaj) and
[comfyanonymous](https://github.com/comfyanonymous).

See [Credits](../../CREDITS.md) for source files, contributors and node mappings.
