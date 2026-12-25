#!/usr/bin/env bash
# Stock ComfyUI side: one fresh server, a cold job and a changed-prompt job.
#   prepare_inputs.py MODELS "$EVIDENCE/inputs" first; then run_stock.sh OUTPUT_NAME PORT
set -euo pipefail
source "$(dirname "$0")/environment.sh"
cd "$LANE/harness"
exec "$LANE/dinkster-nodes/.venv/bin/python" -B -m tools.workflow_benchmark comfyui \
  --server-python "$LANE/stock/venv/bin/python" --repo "$LANE/Dinkster" \
  --workflow "$INPUTS/wan22-ti2v-5b-api.json" --workflow-provenance "$INPUTS/provenance.json" \
  --artifacts "$INPUTS/artifacts.json" \
  --reference-root "$LANE/stock/ComfyUI" --reference-commit "$STOCK_COMMIT" \
  --seed-input 3.seed --seed "$SEED" --changed-text "$INPUTS/changed-text.json" --warm-runs 1 \
  --step-progress 3=20 --gpu-uuid "$GPU_UUID" --sampled-memory-only \
  --port "$2" --output "$EVIDENCE/$1"
