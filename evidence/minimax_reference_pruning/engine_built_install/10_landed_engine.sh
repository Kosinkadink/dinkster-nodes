#!/usr/bin/env bash
# The whole engine-built installation check against the staged bundle of landed
# Dinkster main 09b3c6af: unpack and verify, supervisor-built engine on the Linux
# CPU base, admission preparation for the changed MiniMax pack, the scanner stages,
# provisioning by the engine's pack provisioner, the installed-environment check
# and the Rust row fixture. Reads the public registry; writes nothing to it. CPU only.
set -uo pipefail
export CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu PATH="$HOME/.local/bin:$PATH"
export ATEN_CPU_CAPABILITY=avx2 ONEDNN_MAX_CPU_ISA=AVX2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
L="$HOME/lanes/minimax-reference-pruning-2374"
W=/mnt/c/Users/kosin/comfy-vibe-station/lanes/minimax-reference-pruning-2374
R="$L/landed-09b3c6af"
BUNDLE=admission-09b3c6af.tar.gz
BUNDLE_SHA=580db32c2ef3f8ddf702540aaa62c410bfe727245bf486af542a4780a004dff4
IDENTITY=sha256:c386b277c5c231ff68c526404bb1323f4664bc40f2e7f192378af21cdc60cdb2
HEAD=a52b5a076db35b57b497f83b70ff522f0921cc5d
BASE=b4a8c488dcf40d95bad176c124068dabc6cb63c5

step() { echo; echo "=== $1"; }

step "bundle"
rm -rf "$R" && mkdir -p "$R/bundle" && cd "$R" || exit 1
cp "$W/ordinary-install/x570-bundle/$BUNDLE" . || exit 1
echo "$BUNDLE_SHA  $BUNDLE" | sha256sum -c - || exit 1
tar -xzf "$BUNDLE" -C bundle || exit 1
(cd bundle && sha256sum -c --quiet SHA256SUMS && echo "bundle SHA256SUMS ok ($(wc -l < SHA256SUMS) files)") || exit 1
(cd bundle/engine-release && sha256sum -c --quiet SHA256SUMS && echo "engine-release SHA256SUMS ok") || exit 1
ls bundle bundle/engine-release
echo "release-manifest sha256: $(sha256sum bundle/engine-release/release-manifest.json | cut -d' ' -f1)"

step "checkout"
cd "$L/dinkster-nodes" || exit 1
git -c safe.directory='*' fetch -q "$W/dinkster-nodes" "$HEAD" || exit 1
git checkout -q --detach "$HEAD" || exit 1
git rev-parse HEAD
git status --porcelain | head -3
git merge-base --is-ancestor "$BASE" HEAD && echo "main $BASE is contained"
uv sync --locked --all-packages 2>&1 | grep -E '^ [+-] dinkster' | head -8

step "engine"
uv run --no-sync python -m scripts.prepare_admission_engine \
  --release "$R/bundle/engine-release" --output "$R/admission-runtime" \
  --store "$L/admission-store" \
  --base-manifest "$R/bundle/bases/linux-cpu/manifest.json" \
  --engine-identity "$IDENTITY" || exit 1
python3 - "$R/admission-runtime/runtime.json" <<'PY'
import json, sys
runtime = json.load(open(sys.argv[1]))
packages = runtime.pop("packages")
print(json.dumps(runtime, indent=1))
for name in ("dinkster", "dinkster-api", "dinkster-engine", "dinkster-supervisor",
             "dinkster-inference", "comfy-kitchen", "comfy-aimdo", "torch"):
    print(name, packages.get(name))
PY

step "prepare"
uv run --no-sync python -m scripts.check_default_pack_admission \
  --engine-version 0.0.26 --engine-identity "$IDENTITY" \
  --runtime "$R/admission-runtime" --candidate-base "$BASE" \
  --prepare-output "$R/prepared" > "$R/prepare.log" 2>&1
echo "PREPARE_EXIT $?"
grep -c admissionTiming "$R/prepare.log"
tail -1 "$R/prepare.log" | cut -c1-200
cat "$R/prepared/engine.json"; echo

step "scanner stages"
uv run --no-sync python -m scripts.check_default_pack_admission \
  --engine-version 0.0.26 --engine-identity "$IDENTITY" \
  --runtime "$R/admission-runtime" --prepared-sources "$R/prepared" \
  --pack dinkster-minimax > "$R/scanner.log" 2>&1
echo "SCANNER_EXIT $?"
grep -E '^selected dinkster-(minimax|models|pack-helpers)@' "$R/scanner.log"
echo "selected: $(grep -c '^selected ' "$R/scanner.log"), from the checkout: $(grep -c '^selected .* from git:' "$R/scanner.log")"
grep -E '"end", "pack": "(dinkster-minimax(@[0-9.]+)?|defaults)"' "$R/scanner.log" \
  | sed -E 's/.*"pack": "([^"]+)", "stage": "([^"]+)", "status": "([^"]+)".*/\1  \2  \3/'
grep -E 'isolationError|admission refused' "$R/scanner.log" | cut -c1-260

step "pack path"
cp "$W/nodes-evidence/evidence/minimax_reference_pruning/ordinary_install_check.py" "$R/"
cp "$W/nodes-evidence/evidence/minimax_reference_pruning/engine_built_install/05_pack_path.py" "$R/"
sha256sum "$R/ordinary_install_check.py" "$R/05_pack_path.py"
PYTHONPATH="$L/dinkster-nodes" uv run --no-sync python "$R/05_pack_path.py" "$R" "$IDENTITY" \
  "$R/ordinary_install_check.py" 2>&1 | grep -v admissionTiming
echo "PACK_PATH_EXIT ${PIPESTATUS[0]}"
cp "$R/pack-path/check.json" "$W/ordinary-install/wsl/check-engine-09b3c6af-linux-cpu.json"
tail -3 "$R/pack-path/check.stderr"

step "runtime rows"
PY="$R/pack-path/packs/dinkster-minimax/bin/python"
mkdir "$R/fork-test"
cp "$W/ordinary-install/fork-test/minimax_reference_pruning_test.py" \
   "$W/ordinary-install/fork-test/minimax_reference_pruning_runtime_rows.json" "$R/fork-test/"
cd "$R/fork-test" || exit 1
"$PY" -c "import dinkster_inference.ldm.minimax.reference_pruning as m; print(m.__file__)"
PYTHONPATH="$L/pytest-overlay" "$PY" -m pytest -q -p no:cacheprovider minimax_reference_pruning_test.py 2>&1 | tail -1
echo "ROWS_EXIT ${PIPESTATUS[0]}"
