
## Upstream compatibility

- `TextGenerateLTX2Prompt`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-ltx/src/dinkster_ltx/text_generation.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/9e7bef501473f86a55fa6a2a6b8eb651e0f1ceac/comfy_extras/nodes_textgen.py).
