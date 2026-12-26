#!/usr/bin/env bash
# Dinkster side, on the isolated managed installation: one fresh engine, a cold job and a
# changed-prompt job. The installation must be stopped.
#   run_dinkster.sh OUTPUT_NAME
set -euo pipefail
source "$(dirname "$0")/environment.sh"
build=$(cat "$INSTALLATION/current")
cd "$LANE/harness"
exec env -u PYTHONPATH -u VIRTUAL_ENV HOME="$LANE/dk/home" DINKSTER_HOME="$LANE/dk/home/.dinkster" \
  "$INSTALLATION/builds/$build/python/bin/python3" -B -m tools.workflow_benchmark dinkster \
  --installation "$INSTALLATION" --supervisor-python "$LANE/Dinkster/.run/bootstrap/bin/python3" \
  --isolated-root "$LANE/dk" --repo "$LANE/Dinkster" \
  --workflow "$INPUTS/wan22-ti2v-5b-api.json" --workflow-provenance "$INPUTS/provenance.json" \
  --native-jobs "$INPUTS/native-jobs.json" --artifacts "$INPUTS/artifacts.json" \
  --reference-root "$LANE/stock/ComfyUI" --reference-commit "$STOCK_COMMIT" \
  --seed-input 3.seed --seed "$SEED" --changed-text "$INPUTS/changed-text.json" --warm-runs 1 \
  --step-progress 3=20 --gpu-uuid "$GPU_UUID" --sampled-memory-only \
  --port "${DINKSTER_PORT:-18940}" --output "$EVIDENCE/$1"
