
## Upstream compatibility

- `TextGenerateLTX2Prompt`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-ltx/src/dinkster_ltx/text_generation.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/19c1535e5a381776a768359b551bd95be92b86b7/comfy_extras/nodes_textgen.py).
