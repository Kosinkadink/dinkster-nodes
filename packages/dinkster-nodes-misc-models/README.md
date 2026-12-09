
## Upstream compatibility

- `Ideogram46MagicPrompt`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_ideogram4.py).
- `Ideogram46Snapback`: V3 schema has execution or presentation metadata requiring review. No identity replacement exists; add the node to this pack. Review related schemas before folding it into a consolidated node. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_ideogram4.py).
- `Ideogram4Scheduler`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-misc-models/src/dinkster_misc_models/model_specific_schedulers.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_ideogram4.py).
