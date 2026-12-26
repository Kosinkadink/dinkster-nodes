#!/usr/bin/env bash
# Checks that node_path_gpu.py's imports resolve in the engine-built layout. CPU only.
set -uo pipefail
export CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PATH="$HOME/.local/bin:$PATH"
L="$HOME/lanes/minimax-reference-pruning-2374"
W=/mnt/c/Users/kosin/comfy-vibe-station/lanes/minimax-reference-pruning-2374
R="${1:-$L/landed-09b3c6af}"
cp "$W/ordinary-install/wsl/11_component_imports.py" "$R/"
cd "$L/dinkster-nodes" || exit 1
PYTHONPATH="$L/dinkster-nodes" uv run --no-sync python "$R/11_component_imports.py" "$R"
echo "IMPORTS_EXIT $?"
