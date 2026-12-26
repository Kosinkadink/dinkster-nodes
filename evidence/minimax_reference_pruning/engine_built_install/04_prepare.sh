#!/usr/bin/env bash
# Builds the changed MiniMax pack against the staged engine and binds the complete
# default catalog with its dependency locks, as the repository's admission
# preparation does. Reads the public registry; writes nothing to it. CPU only.
set -uo pipefail
export CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PATH="$HOME/.local/bin:$PATH"
L="$HOME/lanes/minimax-reference-pruning-2374"
IDENTITY=sha256:c19406ed293f3bba66dcc14bc66089e6364cb996f7c5e06e13bb3f54c82a1274
BASE=91bc80f2e62283dc9ee0ec60e9b8b737cdafa285
cd "$L/dinkster-nodes"
rm -rf "$L/prepared"
uv run --no-sync python -m scripts.check_default_pack_admission \
  --engine-version 0.0.26 --engine-identity "$IDENTITY" \
  --runtime "$L/admission-runtime" --candidate-base "$BASE" \
  --prepare-output "$L/prepared" | grep -v admissionTiming | tail -45
echo "PREPARE_EXIT ${PIPESTATUS[0]}"
cat "$L/prepared/engine.json"; echo
ls "$L/prepared" "$L/prepared/pack-locks" | head -60
python3 - "$L/prepared/pack-locks/dinkster-minimax.json" <<'PY'
import json, sys
lock = json.load(open(sys.argv[1]))
print({k: v for k, v in lock.items() if not isinstance(v, (list, dict))})
print("requirements:", lock.get("requirements"))
for package in lock.get("packages", []):
    wheels = package.get("wheels") or []
    print(package["name"], package["version"], [w["filename"] for w in wheels][:2],
          [w["sha256"][:16] for w in wheels][:1], [w.get("url", "")[:70] for w in wheels][:1])
PY
