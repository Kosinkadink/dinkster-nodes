#!/usr/bin/env bash
# One stock report and one Dinkster report with device memory held outside both servers,
# so that FREE_GIB of the card stays free for each: benches/comfy_server/ballast.py of the
# runtime checkout holds the rest until its input closes. Run it under the GPU claim with
# nothing else on the card. Reports are stock-TAG and dinkster-TAG. ballast-TAG.log records
# what the card had free when the holder was ready, before each server started and after it
# left, and whether the holder was alive each time; a pair counts only when every line
# says alive and the free figures before the two servers agree.
#   run_constrained.sh FREE_GIB TAG STOCK_PORT
set -uo pipefail
here=$(dirname "$0")
source "$here/environment.sh"
log=$EVIDENCE/ballast-$2.log
bytes=$(($1 * 1024 * 1024 * 1024))
card() { nvidia-smi --id="$GPU_UUID" --query-gpu=memory.free,memory.used --format=csv,noheader; }

coproc HOLDER {
  CUDA_VISIBLE_DEVICES=$GPU_UUID exec "$LANE/stock/venv/bin/python" \
    "$LANE/dinkster-runtime/benches/comfy_server/ballast.py" "$bytes"
}
holder=$HOLDER_PID
holder_input=${HOLDER[1]}
if ! read -r ready <&"${HOLDER[0]}"; then
  echo "the holder did not start" | tee -a "$log"
  exit 1
fi
note() {
  local alive=GONE
  kill -0 "$holder" 2>/dev/null && alive=alive
  echo "$(date -u +%FT%TZ) $1: free, used $(card); holder $alive" | tee -a "$log"
}
echo "asked to leave $bytes bytes free; holder says $ready" | tee -a "$log"
note "before stock"
"$here/run_stock.sh" "stock-$2" "$3"
echo "stock exit $?" | tee -a "$log"
note "after stock, before Dinkster"
"$here/run_dinkster.sh" "dinkster-$2"
echo "Dinkster exit $?" | tee -a "$log"
note "after Dinkster"
# Closing the holder's input is what releases its memory.
eval "exec ${holder_input}>&-"
wait "$holder"
note "after release"
