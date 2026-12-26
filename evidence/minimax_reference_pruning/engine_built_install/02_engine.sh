#!/usr/bin/env bash
# Clones dinkster-nodes at the pull request head and lets the supervisor build the
# staged engine on its Linux CPU base. CPU only.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PATH="$HOME/.local/bin:$PATH"
L="$HOME/lanes/minimax-reference-pruning-2374"
W=/mnt/c/Users/kosin/comfy-vibe-station/lanes/minimax-reference-pruning-2374
HEAD=d7779ea9f5fcaab29610517c5ea8cbf1f9e36ce1
IDENTITY=sha256:c19406ed293f3bba66dcc14bc66089e6364cb996f7c5e06e13bb3f54c82a1274
cd "$L"
if [ ! -d dinkster-nodes/.git ]; then
  git -c safe.directory='*' clone -q --no-hardlinks "$W/dinkster-nodes" dinkster-nodes
fi
cd dinkster-nodes
git checkout -q --detach "$HEAD"
git rev-parse HEAD
git status --porcelain | head -3
uv sync --locked --all-packages 2>&1 | tail -3
echo "manifest sha256: $(sha256sum "$L/bundle/engine-release/release-manifest.json" | cut -d' ' -f1)"
rm -rf "$L/admission-runtime"
uv run --no-sync python -m scripts.prepare_admission_engine \
  --release "$L/bundle/engine-release" --output "$L/admission-runtime" \
  --store "$L/admission-store" \
  --base-manifest "$L/bundle/bases/linux-cpu/manifest.json" \
  --engine-identity "$IDENTITY"
python3 - "$L/admission-runtime/runtime.json" <<'PY'
import json, sys
runtime = json.load(open(sys.argv[1]))
packages = runtime.pop("packages")
print(json.dumps(runtime, indent=1))
for name in ("dinkster", "dinkster-api", "dinkster-engine", "dinkster-inference", "comfy-kitchen",
             "comfy-aimdo", "torch", "transformers", "numpy"):
    print(name, packages.get(name))
PY
echo ENGINE_DONE
