#!/usr/bin/env bash
# Provisions the MiniMax pack on the staged engine with the engine's provisioner,
# runs the installed-environment check there, then the pack's selected tests.
set -uo pipefail
export CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PATH="$HOME/.local/bin:$PATH"
export ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
L="$HOME/lanes/minimax-reference-pruning-2374"
W=/mnt/c/Users/kosin/comfy-vibe-station/lanes/minimax-reference-pruning-2374
IDENTITY=sha256:c19406ed293f3bba66dcc14bc66089e6364cb996f7c5e06e13bb3f54c82a1274
cp "$W/nodes-evidence/evidence/minimax_reference_pruning/ordinary_install_check.py" "$L/"
cp "$W/ordinary-install/wsl/05_pack_path.py" "$L/"
sha256sum "$L/ordinary_install_check.py"
rm -rf "$L/pack-path"
cd "$L/dinkster-nodes"
PYTHONPATH="$L/dinkster-nodes" uv run --no-sync python "$L/05_pack_path.py" "$L" "$IDENTITY" "$L/ordinary_install_check.py"
echo "PACK_PATH_EXIT $?"
cp "$L/pack-path/check.json" "$W/ordinary-install/wsl/check-engine-0.0.26-linux-cpu.json" 2>/dev/null
tail -5 "$L/pack-path/check.stderr" 2>/dev/null
