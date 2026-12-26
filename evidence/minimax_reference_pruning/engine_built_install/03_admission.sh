#!/usr/bin/env bash
# Runs the repository's own admission of the changed MiniMax pack against the
# supervisor-built staged engine: candidate build and lock, scanner stages,
# provisioning by the engine's pack provisioner, and the pack's selected tests.
# Reads the public registry; writes nothing to it. CPU only.
set -uo pipefail
export CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PATH="$HOME/.local/bin:$PATH"
export ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
L="$HOME/lanes/minimax-reference-pruning-2374"
IDENTITY=sha256:c19406ed293f3bba66dcc14bc66089e6364cb996f7c5e06e13bb3f54c82a1274
BASE=91bc80f2e62283dc9ee0ec60e9b8b737cdafa285
cd "$L/dinkster-nodes"
which bwrap || echo "bwrap: not installed"
uv run --no-sync python -m scripts.check_default_pack_admission \
  --engine-version 0.0.26 --engine-identity "$IDENTITY" \
  --runtime "$L/admission-runtime" --candidate-base "$BASE" \
  --pack dinkster-minimax
echo "ADMISSION_EXIT $?"
