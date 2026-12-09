
## Upstream compatibility

- `BatchLatentsNode`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-latent/src/dinkster_latent/post_processing.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/914894e84ba3cf23011d29307f9b5b9c28f9768b/comfy_extras/nodes_post_processing.py).
