#!/usr/bin/env bash
# Plan or build the isolated development installation that runs Wan natively: the engine
# checkout, the managed Wan pack source, the packs the template's nodes come from, the
# helper library and the runtime wheel.
#   develop.sh --plan
#   develop.sh --approve sha256:DIGEST_FROM_PLAN --yes
# The build starts the engine; stop it (dkenv stop --yes) before measuring.
set -euo pipefail
source "$(dirname "$0")/environment.sh"
N=$LANE/dinkster-nodes/packages
if [ ! -d "$LANE/managed/wan" ]; then
  (cd "$LANE/dinkster-nodes" && uv run --script scripts/build_native_worker.py "$LANE/managed/wan" --managed-source --pack wan)
fi
packs=()
for name in models conditioning sampling latent video image utilities vision-sam3; do
  packs+=(--pack-source "$N/dinkster-nodes-$name")
done
dkenv develop --source "$LANE/Dinkster" --pack-source "$LANE/managed/wan" "${packs[@]}" \
  --library-source "$N/dinkster-pack-helpers" \
  --library-source "$(ls "$LANE"/wheels/dinkster_runtime-*.whl)" \
  --variant linux-nvidia --variants "$LANE/dk/variants.toml" --data "$LANE/dk/store" \
  --port "${DINKSTER_PORT:-18940}" "$@"
