#!/usr/bin/env bash
# Runs the dinkster-inference fork test, with the rows produced by the Rust selector,
# against the library the provisioned pack environment imports. CPU only.
set -uo pipefail
export CUDA_VISIBLE_DEVICES="" PATH="$HOME/.local/bin:$PATH"
L="$HOME/lanes/minimax-reference-pruning-2374"
W=/mnt/c/Users/kosin/comfy-vibe-station/lanes/minimax-reference-pruning-2374
PY="$L/pack-path/packs/dinkster-minimax/bin/python"
rm -rf "$L/fork-test" && mkdir "$L/fork-test"
cp "$W/ordinary-install/fork-test/minimax_reference_pruning_test.py" \
   "$W/ordinary-install/fork-test/minimax_reference_pruning_runtime_rows.json" "$L/fork-test/"
sha256sum "$L/fork-test/"*
[ -d "$L/pytest-overlay" ] || uv pip install -q --python "$PY" --target "$L/pytest-overlay" pytest
cd "$L/fork-test"
"$PY" -c "import dinkster_inference.ldm.minimax.reference_pruning as m; print(m.__file__)"
PYTHONPATH="$L/pytest-overlay" "$PY" -m pytest -q -p no:cacheprovider minimax_reference_pruning_test.py 2>&1 | tail -3
echo "ROWS_EXIT ${PIPESTATUS[0]}"
