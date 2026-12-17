
## Upstream compatibility

- `NormalizeVideoLatentStart`: Update the existing native replacement; do not register a duplicate node. Update the existing native schema and execute method in packages/dinkster-nodes-latent/src/dinkster_latent/video_latent_ops.py; preserve its node ID and replacement mapping. [Upstream source](https://github.com/Comfy-Org/ComfyUI/blob/de699d5f3fe0152b516a6542982941bd95267da8/comfy_extras/nodes_kandinsky5.py).
