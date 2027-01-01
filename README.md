# dinkster-nodes

This repository holds the first-party node packs for
[Dinkster](https://github.com/Kosinkadink/Dinkster) and the
[helper library](packages/dinkster-pack-helpers/) they share.

## Run workflows

To use these nodes, install [Dinkster Desktop](https://github.com/Kosinkadink/Dinkster-Desktop#install-and-open-desktop).
Its setup downloads the engine and the default packs, so you do not need this
checkout. During setup, [choose your GPU](https://github.com/Kosinkadink/Dinkster#choose-your-gpu):

- Windows x64 and Linux x86-64 use an NVIDIA GPU with CUDA. Check
  [NVIDIA compatibility](https://github.com/Kosinkadink/Dinkster/blob/main/docs/environments-and-updates.md#choosing-the-nvidia-variant)
  if you have an older card or driver.
- Apple Silicon Macs with macOS 14 or newer use MPS.

Not every model runs on every device. Check the
[supported models](https://github.com/Kosinkadink/Dinkster/blob/main/SUPPORTED.md)
before bringing over a workflow. The optional [NVIDIA RTX](packages/dinkster-nodes-nvidia-rtx/)
pack needs an NVIDIA RTX card and is not available on Apple Silicon.

To work from a terminal instead, [install the CLI](https://github.com/Kosinkadink/Dinkster/blob/main/docs/install.md#install-from-pip)
and run one setup command. On NVIDIA, `--variant` selects the CUDA build and
`--gpu 0` assigns the first card. Use the index from `nvidia-smi` to select
another card.

| Computer | Setup command |
| --- | --- |
| Windows with NVIDIA | `dinkster setup --variant win-nvidia --gpu 0` |
| Linux with NVIDIA | `dinkster setup --variant linux-nvidia --gpu 0` |
| Apple Silicon | `dinkster setup --variant mac-arm64` |

These guides describe this checkout. Your installed versions may differ.

## Packs

This checkout builds eight packs. Each name links to that pack's guide.

| Pack | Pack name | What it covers |
| --- | --- | --- |
| [Core](packages/dinkster-nodes-core/) | `dinkster-core` | Model loading and patching, conditioning, latents and sampling |
| [Media](packages/dinkster-nodes-media/) | `dinkster-media` | Images, masks, regions, poses, video, audio and model upscaling |
| [Model Families](packages/dinkster-nodes-model-families/) | `dinkster-model-families` | Nodes for one model family each, such as Flux, Wan, LTX, Qwen and MiniMax |
| [Vision](packages/dinkster-nodes-vision/) | `dinkster-vision` | Detection, segmentation, depth, pose and background removal models |
| [3D](packages/dinkster-nodes-3d/) | `dinkster-3d` | Meshes, Gaussian splats, cameras, baking and 3D files |
| [Utilities](packages/dinkster-nodes-utilities/) | `dinkster-utilities` | Values, text, math, lists, switches and previews |
| [Partner Nodes](packages/dinkster-nodes-remote/) | `dinkster-nodes-remote` | Client for nodes that run on partner services through the Dinkster gateway |
| [NVIDIA RTX](packages/dinkster-nodes-nvidia-rtx/) | `dinkster-nvidia-rtx` | RTX Video Super Resolution, HDR and Frame Generation |

The first seven are the default set, and NVIDIA RTX is optional. Each pack
updates as a unit. Node ids keep their namespaces: for example,
`dinkster.sampling.k_sampler` belongs to Core.

## Credits

Dinkster develops and maintains these packs, and fixes and features are made
in this repository. They build on work by the ComfyUI community:

- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) was created by
  [comfyanonymous](https://github.com/comfyanonymous) and is developed by
  Comfy-Org and its contributors. These packs define import rules for
  individual ComfyUI nodes. The contributors who first added the corresponding
  files to ComfyUI include comfyanonymous,
  [kijai](https://github.com/kijai), Terry Jia, Jedrzej Kosinski,
  [pythongosssss](https://github.com/pythongosssss),
  [Talmaj](https://github.com/Talmaj), Yousef R. Gamaleldin and thirty other
  contributors.
- [ComfyUI-KJNodes](https://github.com/kijai/ComfyUI-KJNodes) was created by
  kijai. Its crop and uncrop by mask, Color Match, Grow Mask With Blur, batch
  tools, constants and switches map onto nodes in Core, Media and Utilities.
- [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite)
  is by Austin Mroz, Jedrzej Kosinski, kijai and other contributors. Its video
  and image loaders, Video Combine, Video Info and batch nodes map onto nodes
  in Media and Core.
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) was created by
  [city96](https://github.com/city96). Its loaders map onto Load Diffusion
  Model and Load CLIP.
- [Nvidia RTX Nodes for ComfyUI](https://github.com/Comfy-Org/Nvidia_RTX_Nodes_ComfyUI)
  is by Comfy-Org. The NVIDIA RTX pack adapts it and keeps its
  [LICENSE](packages/dinkster-nodes-nvidia-rtx/LICENSE) and
  [NOTICE](packages/dinkster-nodes-nvidia-rtx/NOTICE).
- [comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux)
  is by [Fannovel16](https://github.com/Fannovel16). The Media pose nodes
  read and write the OpenPose-style JSON it produces.

[CREDITS.md](CREDITS.md) lists source files, contributors and node mappings.
A mapping for one node does not guarantee that a whole workflow will import
or produce the same output. If a credit is missing or wrong, please open an issue.

## Find and update packs

In the environment where you installed the Dinkster CLI, search the registry
by pack name or node type. The directory and pack names differ: the pack in
[packages/dinkster-nodes-utilities](packages/dinkster-nodes-utilities/) is
named `dinkster-utilities`.

```sh
dinkster pack --registry https://registry.dinkster.org search dinkster-utilities
```

For an active managed installation, replace `ROOT` with the environment root
and `VERSION` with the version to install. Use `install` for an addition or
exact replacement, or `update` for an installed registry pack. Review the
proposed snapshot before confirming. These operations keep the engine and base
fixed.

```sh
dinkster pack --root ROOT --registry https://registry.dinkster.org install dinkster-utilities@VERSION
dinkster pack --root ROOT update dinkster-utilities
```

For a channel update, review `dinkster update --plan` before `dinkster update`.
See [registry selection and compatibility](https://github.com/Kosinkadink/Dinkster/blob/main/docs/install.md#prepare-compatible-registry-pack-sources)
for the difference between a pack update and a runtime update.

## Write a node

For an independent pack, start with the [pack template](https://github.com/Kosinkadink/dinkster-pack-template)
and [authoring guide](https://github.com/Kosinkadink/Dinkster/blob/main/docs/pack-authoring.md).
For a first-party change, find the pack in [packages](packages/). Follow
`[pack.entry] nodes` in its `dinkster-pack.toml` to the node collection, add
the class there, update the English locale and add tests under that pack's
`tests/`. See [contributor conventions](AGENTS.md) for shared declarations,
type registration, GPU scheduling and version requirements, and
[Development](docs/maintaining.md#development) for the checks to run.

When a node maps from someone else's node or adapts their code, name the
source repository and commit in the pull request, keep any license and notice
files the source requires, and add the source to [CREDITS.md](CREDITS.md).

## Maintaining

Building or testing a pack does not submit it to the registry. Pull requests,
merge groups and forks cannot publish. The [maintainer guide](docs/maintaining.md)
covers:

- [Development](docs/maintaining.md#development)
- [Native MiniMax worker](docs/maintaining.md#native-minimax-worker)
- [Publication](docs/maintaining.md#publication)
- [Installed environment receipts](docs/maintaining.md#installed-environment-receipts)
- [Registry publisher credentials](docs/maintaining.md#registry-publisher-credentials)

## License

This repository is licensed under the GNU General Public License v3.0; see
[LICENSE](LICENSE). The NVIDIA RTX pack carries its own
[LICENSE](packages/dinkster-nodes-nvidia-rtx/LICENSE) and
[NOTICE](packages/dinkster-nodes-nvidia-rtx/NOTICE).
