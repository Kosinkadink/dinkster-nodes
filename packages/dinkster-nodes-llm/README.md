
## Upstream compatibility

- `TextGenerate`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-llm/src/dinkster_llm/text_generation.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/908b255d84823bcd8449ce149bdd1ef3706a6490/comfy_extras/nodes_textgen.py).
