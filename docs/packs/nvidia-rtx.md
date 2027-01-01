# NVIDIA RTX (`dinkster-nvidia-rtx`)

NVIDIA RTX is an optional [Dinkster](https://github.com/Kosinkadink/Dinkster)
pack with three nodes: RTX Video Super Resolution, RTX Video HDR and RTX Video
Frame Generation. It is not part of the default set.

See the [repository guide](../../README.md) for setup and for how packs are
installed and updated. This guide describes the checkout.

## Requirements

The nodes need an NVIDIA RTX graphics card, a compatible NVIDIA driver and
CUDA-enabled PyTorch, on Windows or Linux. Frame Generation requires an RTX 40
series card or later. They are not available on Apple Silicon. The
[manifest](../../packages/dinkster-nodes-nvidia-rtx/dinkster-pack.toml) pins NVIDIA's `nvidia-vfx` 0.2.0.0 wheels for
Linux x86-64 and for Windows x64 and ARM64. The NVIDIA library is loaded when
a node runs, not when the pack loads.

## Layout

The manifest names `dinkster_nvidia_rtx:NODES` as the node collection. Source
is under [src/dinkster_nvidia_rtx](../../packages/dinkster-nodes-nvidia-rtx/src/dinkster_nvidia_rtx/). Its tests are in
the repository's [tests/test_nvidia_rtx.py](../../tests/test_nvidia_rtx.py).

## Credits

This pack adapts [Nvidia RTX Nodes for ComfyUI](https://github.com/Comfy-Org/Nvidia_RTX_Nodes_ComfyUI)
by Comfy-Org, at commit [`38d790de`](https://github.com/Comfy-Org/Nvidia_RTX_Nodes_ComfyUI/commit/38d790ded00650681fa3645362efe28c8560cf40).
Import rules map the three original nodes to their RTX counterparts. The
pack's [LICENSE](../../packages/dinkster-nodes-nvidia-rtx/LICENSE) and [NOTICE](../../packages/dinkster-nodes-nvidia-rtx/NOTICE) state the terms. NVIDIA's
`nvidia-vfx` package is a separate dependency under NVIDIA's own license.

[Credits](../../CREDITS.md#nvidia-rtx-nodes-for-comfyui) lists the three nodes.
