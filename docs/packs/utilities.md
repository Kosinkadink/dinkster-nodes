# Utilities (`dinkster-utilities`)

Utilities holds the small [Dinkster](https://github.com/Kosinkadink/Dinkster)
nodes that connect the rest of a workflow: values, text, math, lists, switches
and previews. It is one of the seven default packs.

See the [repository guide](../../README.md) for setup and for how packs are
installed and updated. This guide describes the checkout.

## What it contains

| Namespace | Covers |
| --- | --- |
| `dinkster.text` | Compare, concatenate, format, match, replace, extract and save text |
| `dinkster.utilities` | Int, Float, Boolean, Text, Primitive and Seed values, Math Expression, lists, Switch and other logic, curves, Resolution and Preview |

## Layout

The [manifest](../../packages/dinkster-nodes-utilities/dinkster-pack.toml) names `dinkster_utilities:NODES` as the node
collection. Source is under [src/dinkster_utilities](../../packages/dinkster-nodes-utilities/src/dinkster_utilities/), with tests in
[tests](../../packages/dinkster-nodes-utilities/tests/) and node names in [locales](../../packages/dinkster-nodes-utilities/locales/). `dinkster-pack.toml` is
the public boundary: `NODES` and `register_types` are host wiring, not a
Python API for other packs.

## Credits

Most Utilities nodes have a [ComfyUI](https://github.com/Comfy-Org/ComfyUI)
counterpart.
The ComfyUI files behind them were first added by Terry Jia,
[comfyanonymous](https://github.com/comfyanonymous), Dante, Yousef R.
Gamaleldin ([yousef-rafat](https://github.com/yousef-rafat)),
[pythongosssss](https://github.com/pythongosssss), Jedrzej Kosinski,
mligaintart, Chenlei Hu, Christian Byrne and AustinMroz.

Constants, switches and previews from kijai's
[KJNodes](https://github.com/kijai/ComfyUI-KJNodes) map onto Utilities nodes,
and its tensor loop opens as a Repeat frame. Three pass-through converters
from [Video Helper Suite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
are removed when a workflow opens, with their wires joined.

See [Credits](../../CREDITS.md) for source files, contributors and node mappings.
