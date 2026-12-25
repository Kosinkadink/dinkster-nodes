#!/usr/bin/env bash
# Alternate the two systems, ComfyUI first, each in a fresh server: PAIRS reports a side,
# named stock-N and dinkster-N. Run it under the GPU claim with nothing else timing on the
# host, then summarize with the harness's tools/workflow_benchmark_series.py.
#   run_series.sh PAIRS STOCK_PORT
set -euo pipefail
here=$(dirname "$0")
for pair in $(seq 1 "$1"); do
  "$here/run_stock.sh" "stock-$pair" "$2"
  "$here/run_dinkster.sh" "dinkster-$pair"
  # The engine's port stays bound for a while after its supervisor stops it.
  sleep 60
done
