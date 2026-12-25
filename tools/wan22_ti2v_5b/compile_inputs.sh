#!/usr/bin/env bash
# Replace the hand-written native job requests under $EVIDENCE/inputs with the ones the
# workflow compiler writes from the same two API graphs, so the Dinkster side runs what
# `dinkster workflow run` submits: K Sampler as the nodes the editor puts in its place.
# The installation's engine must be running (develop.sh leaves it so); nothing is
# submitted to it. prepare_inputs.py MODELS "$EVIDENCE/inputs" first.
#   compile_inputs.sh CAPTURE_PORT
# COMPILER is the compiler's executable and COMPILER_NAME the line the export records.
set -euo pipefail
here=$(dirname "$0")
source "$here/environment.sh"
compiler=${COMPILER:-$LANE/wf/unpacked/dinkster_workflow/workflow}
python=$LANE/dinkster-nodes/.venv/bin/python
"$python" "$here/compiled_jobs.py" graphs "$INPUTS"
for job in 0 1; do
  rm -f "$INPUTS/job-$job.request.json"
  "$python" "$here/capture_compiled.py" "$1" "${DINKSTER_PORT:-18940}" "$INPUTS/job-$job.request.json" &
  capture=$!
  sleep 1
  # The compiler's run ends with the refusal the capture answers its job request with.
  (cd "$LANE/dk" && env -u PYTHONPATH HOME="$LANE/dk/home" DINKSTER_HOME="$LANE/dk/home/.dinkster" \
    "$compiler" run "$INPUTS/job-$job.json" "http://127.0.0.1:$1" default >"$INPUTS/job-$job.compiler.json") || true
  kill "$capture"
  wait "$capture" 2>/dev/null || true
  test -s "$INPUTS/job-$job.request.json"
done
"$python" "$here/compiled_jobs.py" bind "$INPUTS" "${COMPILER_NAME:-dinkster-workflow 0.1.1 (workflow run)}"
