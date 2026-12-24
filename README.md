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
.venv-native/bin/python -I -c 'from dinkster_api.v1 import device_reclaimer; import dinkster_minimax, dinkster_runtime, tokenizers'
```

Keep the engine and API at the locked revision. Two development builds report
0.0.21, but only the paired build provides `device_reclaimer`. Dependency
resolution accepts both. The import check rejects the incompatible build
before worker startup. Verify the hook in the first eligible release before
using a published version in place of the lock.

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

## Optional Rust runtime

The ordinary packs are the only catalog of a Python and a Rust install. Node
signatures are the same in both, so a saved graph opens in either. A private
add-on wheel turns Rust routes on. It lists the routes and pins the
`dinkster-runtime` wheel it was built for. Never publish it:

```sh
uv run --script scripts/build_native_worker.py /tmp/addon --addon "$RUNTIME_WHEEL" --route minimax-h3
```

`minimax-h3` runs MiniMax H3 diffusion, text encoder and VAE files chosen in
the ordinary loader nodes. Select the runtime wheel and the add-on as library
sources of a development snapshot, beside the unchanged pack sources:

```sh
dinkster develop --root /absolute/environment --source /absolute/Dinkster \
  --pack-source packages/dinkster-nodes-minimax --pack-source packages/dinkster-nodes-models \
  --library-source packages/dinkster-pack-helpers \
  --library-source "$RUNTIME_WHEEL" --library-source /tmp/addon/dinkster_native_addon-*.whl \
  --variant linux-nvidia --plan
```

Leave the last two sources out for a Python install of the same packs. Another
add-on, built for a newer runtime wheel or more routes, is a new snapshot.
The add-on alone depends on the NVIDIA cuBLAS wheel the runtime library links,
and takes the copy a CUDA build of Torch already installed. No CUDA toolkit or
library path is needed, and a Python install gains no dependency.

A development snapshot has no workflow compiler. Add the published
`dinkster-workflow` wheel as one more `--library-source` to use
`dinkster workflow check` and `dinkster workflow run` against it.
`dinkster-env restore N` returns to an earlier snapshot with the runtime and
routes it had. In a snapshot, `python -m dinkster_pack_helpers.native_runtime
dinkster_minimax` prints the listed routes and, when they cannot run, the reason.

A file of a listed route refuses with that reason when the runtime is missing,
another version, another build of the same version, lacks a binding the pack
calls, cannot load its library or sees no CUDA device. It does not fall back to
Python. Files of other families load in Python as before. A Python node given
a Rust model, CLIP or VAE names the operation the route lacks.

Inputs and nodes only a Rust route runs stay in the ordinary catalog, so a
graph that uses them keeps its values and links on a Python install. Running
one there, or with a model Python loaded, fails with an error that names the
input or node and the route it needs. An install that does not list the route
shows the same reason on the node, hides such an input until a graph wires it,
and leaves such a node out of node search. That is layout: signatures do not
change.

A Rust model samples whole in its runtime, from noise on a simple schedule.
K Sampler does that, and so do the Prepare Sampling, guider and Sampler Custom
Advanced nodes the editor puts in its place, as long as the noise, sampler and
sigmas reach the last node unchanged. Anything else is refused by name.

## Publication

Building or testing a pack does not submit it to the public registry.
Pull requests, merge groups and forks cannot publish.

For a local rehearsal, run `uv run --no-sync python -m scripts.select_official_packs
--before <full-base-sha>` to list release candidates. Changed wheel sources count
even without a version bump so immutable-version checks still see them. A new
branch with no base validates the catalog without requesting releases.

`publication_plan(root, before, pack=name)` selects the changed pack and any
changed providers and consumers connected to it, in provider-first order. Omit
`pack` to see all groups. Use `validation` for preparation, never for submission:
it includes reverse consumers and their providers. Shared helper, tooling, engine
or dependency changes require broad validation. Matching project and editable
lock version bumps alone do not. The snapshot workflow still selects all 36
defaults and the helper independently of this push plan.

For read-only candidate checks, use a clean checkout and a new output directory:

```sh
uv run --no-sync python -m scripts.check_release_candidates --before "$BASE" \
  --inputs verified-inputs --output candidate-results --registry "$REGISTRY"
```

Supply verified `engine`, `bases`, `sources` and `locks` directories from the
native builds. Each group rebuilds its validation wheels, checks input bytes,
and compares archives and native locks with public records without credentials.
An unchanged required provider must already be active. `--first <pack>` changes
the order without excluding any group. `results.json` records each group's
release names, validation scope, unpublished subset and any failure. A failed group leaves the
command nonzero after its independent peers run. Shared changes use one broad
check; invalid catalog identities or manifests stop routing before any build.
This command cannot submit releases and does not replace scanner admission.

For an offline policy rehearsal, collect each `scripts.check_native_candidates`
output under `native/<variant>` for every variant in the verified engine. Run
`uv run --no-sync python -m scripts.check_candidate_receipts --before "$BASE"
--inputs verified-inputs --native native --gates gates.json`. The trusted JSON
input names `head`, `before`, `engineRelease` (manifest digest), `native`
(variant to `results.json` SHA-256 digest), `shared` (`sources`, `contracts`,
`tests`) and `groups` (directory name to checks for each native success).
Each group supplies `validation`, ordered `unpublished` names and `providers`,
`preflight`, `scanner`, `installed` results. Use `pass` or `fail` for checks.
Include providers explicitly in installed validation. A failed group leaves
the exit status nonzero but preserves eligible names in independent groups.
Failed shared checks or incomplete or inconsistent evidence invalidate the
whole report. This tool does not authenticate its inputs or authorize releases.

A main push publishes selected versions only after all checks, native dependency locks, selected
wheel admission and isolated publisher/scanner checks pass. The publisher uses
the same source wheels and native locks those jobs checked. It compares the
selected set with existing public versions without credentials before submitting
anything: changed bytes or install locks require a version bump. Identical public
versions are not resubmitted. Submissions are serialized without cancellation,
and the job waits for public activation rather than treating a queue receipt as
acceptance. The credential is available only to the submission step.

Publication preparation requires every declared pack dependency to have a
matching version in the prepared source set. A partial `--pack` selection must
include its providers; the normal full-catalog workflow supplies them together.
Every pack must also admit the pinned published engine.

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
