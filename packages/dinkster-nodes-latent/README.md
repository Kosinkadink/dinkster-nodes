
## Upstream compatibility

- `BatchLatentsNode`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-latent/src/dinkster_latent/post_processing.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/d9e719ead762b978bab04d22b25b089e5ba03dbb/comfy_extras/nodes_post_processing.py).
