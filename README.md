# dinkster-nodes

First-party Dinkster node packs and their shared helper library. The development
lock installs matching engine, API and supervisor release wheels. Publication
and upstream compatibility checks use the same release pinned under
`tool.dinkster.published` in `pyproject.toml`.

## Development

Install uv, then run:

```sh
uv sync --locked --all-packages
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pyright
uv run --no-sync pyright --pythonplatform Windows
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu uv run --no-sync pytest tests
CUDA_VISIBLE_DEVICES="" DINKSTER_ACCELERATOR=cpu uv run --no-sync pytest packages/dinkster-nodes-*/tests
```

Run root and package tests in separate processes because they reuse module names.
The workspace selects CPU PyTorch wheels on Linux and Windows. Installed engine
dependencies are ordinary wheels; local editable installs are limited to packs
and the helper library in `packages/`.

Hosted pull-request and main checks use the same locked workspace. Root and
package tests each run in two disjoint file shards. Shader tests use the CPU
software renderer.

## Native MiniMax worker

Use a separate environment for native H3. The local `+native` wheels expose
H3, model-only LoRA, MultiGPU CFG Split, CLIP Text Encode and KSampler. They
share package names with the full Torch wheels, so never mix the two sets or
publish local builds. The engine reads the pack version from the manifest and
records the local wheel version separately as its source.

On Linux, set `RUNTIME_WHEEL` to the matching platform wheel built from
`dinkster-runtime` with its CUDA FFI library. Use a new output directory:

```sh
uv run --script scripts/build_native_worker.py /tmp/native-packs
UV_PROJECT_ENVIRONMENT=.venv-native uv sync --locked --only-group native-worker --python 3.12
uv pip install --python .venv-native/bin/python "$RUNTIME_WHEEL" /tmp/native-packs/*.whl
uv pip check --python .venv-native/bin/python
.venv-native/bin/python -I -c 'from dinkster_api.v1 import device_reclaimer, has_grant; import dinkster_minimax, dinkster_runtime, tokenizers'
```

The engine and API must be the build these packs are paired with. A worker
that manages memory asks the engine whether a call holds a grant
(`dinkster_api.v1.has_grant`, first in Kosinkadink/Dinkster 8dc14032). The
import check rejects a build without it before worker startup, and a worker
started anyway refuses each native call by name when it plans it, before
anything is admitted or sampled. Direct callers, who plan nothing, are not
affected.

When the locked release lacks an API the import check names, build the
engine's own development wheels from the paired commit and install them over
the locked ones before the two checks. In a clean checkout of the engine at
that commit, with new output paths:

```sh
uv run --no-project --python 3.12 scripts/download_frontend.py --output /tmp/engine-frontend.zip
uv run --no-project --python 3.12 --with packaging==26.2 -m scripts.build_release --frontend-artifact /tmp/engine-frontend.zip --output /tmp/engine-wheels
```

Then, here:

```sh
(cd /tmp/engine-wheels && sha256sum -c SHA256SUMS)
uv pip install --python .venv-native/bin/python /tmp/engine-wheels/*.whl
```

`release-manifest.json` beside the wheels names the commit they were built
from. Never publish these wheels or lock them. Dependency resolution cannot
tell paired builds apart: two development builds have reported one version
while only one of them provided `device_reclaimer`, and a build numbered like
a paired one can lack `has_grant`. Only the import check tells. Verify it in
the first eligible release before using a published version in place of the
lock.

Prepare the four installed pack catalogs and serve them in one isolated
worker group with `require_catalog=True`. This keeps model and encoder handles
in one process and lets the next job replace a crashed worker. Use the simple
schedule and full denoise. This setup does not change the server's default pack list.

The native loader defaults to one GPU. Set `devices` to two, or connect
MultiGPU CFG Split on one model branch, to let the sampler use up to two
visible GPUs for guidance or independent windows. With one visible GPU it
keeps that work on one card. Set `DINKSTER_DEVICE_HINTS=off` in the worker
environment before startup to ignore both requests and the Python model,
CLIP and VAE selectors. This does not change which GPUs the worker can see.

## Publication

Building or testing a pack does not submit it to the public registry.
Pull requests, merge groups and forks cannot publish.

A main push affecting pack sources or publication inputs publishes
their declared versions only after all checks, native dependency locks, selected
wheel admission and isolated publisher/scanner checks pass. The publisher uses
the same source wheels and native locks those jobs checked. It compares the
selected set with existing public versions without credentials before submitting
anything: changed bytes or install locks require a version bump. Identical public
versions are not resubmitted. Submissions are serialized without cancellation,
and the job waits for public activation rather than treating a queue receipt as
acceptance. The credential is available only to the submission step.

This repository is the only publisher of these packs. The engine does not
publish them; the two repositories must never publish the same pack name
concurrently.

## Installed environment receipts

`tools/macos_workflow_receipt.py` reads the active snapshot from
`builds/N/build.json` when the install root has `environment.json`. Historical
roots without that marker still use `generations/N/generation.json`. A migrated
root never falls back to legacy metadata when its build record is missing.
Receipts expose `installedSnapshot` and `build.json`; `installedGeneration` and
`generation.json` remain available for existing receipt readers. Wire format
identifiers and runtime `generation` fields remain unchanged.

The pack builder and selected-test runner accept `--snapshot-python`.
Their existing `--generation-python` spelling remains an alias for automation;
both select the same interpreter. Admission runtime paths remain unchanged.

## Registry publisher credentials

First-party packs use the same self-service credentials as third-party packs.
The `dinkster` publisher is already bound to its Dinkster account. Credential
cutover requires a confirmed publication through the normal workflow before
the previous credential is revoked.

Open [publisher accounts](https://id.dinkster.org/registry), sign in with the
Dinkster account or organization bound to the reserved `dinkster` publisher,
select that account or organization and choose **Refresh tokens**. The reserved
name is not available for a public claim; do not repeat its initial binding.

To rotate its credential, choose an expiry at most 90 days away,
optionally restrict the token to one pack, then choose **Create token**. Save
the one-time value privately as the workflow's `DINKSTER_REGISTRY_TOKEN` Actions
secret. Never commit it or print it in logs or command arguments. Refreshing
the page cannot recover the value.

For cutover or rotation, install the replacement credential, confirm a
publication through the normal workflow, then revoke the previous credential
on the same page and remove its obsolete Actions secret. Maintainers record the
confirmed first-party publication, token revocation and Actions-secret removal
on issue 698 of the private `Kosinkadink/comfy-vibe-station` tracker before
declaring cutover complete. Do not revoke the existing credential before that
confirmation or publish manually to demonstrate cutover.
Expired and revoked tokens cannot publish. Publisher registration does not
change admission, scanning or the official publisher tier.
