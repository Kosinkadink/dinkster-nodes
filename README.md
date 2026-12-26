# dinkster-nodes

First-party Dinkster node packs and their shared helper library. The development
lock installs matching engine, API and supervisor release wheels. The engine's
`dinkster[inference]` extra selects the inference version for CI. When updating
the published engine URLs, run `uv lock` and commit the result. Publication
checks every engine variant against the locked inference wheel and the
platform wheels for Kitchen and AIMDO before building packs.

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

`scripts.protected_publication.publish_main` is dormant. No workflow, CLI or
credential is wired to it. Its integration contract is limited to ordinary
protected `main` pushes in this repository. A trusted workflow must pass direct
job results and outputs (`needs`), never a copy from a checkout or artifact.
The digest binds inputs;
only the protected workflow can establish who ran the checks.

Each job emits the three strings from `job_proof(job, *digests, packs=...,
conflict=...)` after checking the indicated inputs. Use `qualification_digest`
on each directory in order. Bind the actual installed test list, not just the
requested list. Every proof includes the job slot, push range, run and attempt.
Pass one `{result, outputs}` per unique slot. Use the platform conclusion,
not a self-reported result. Reject duplicate slots before constructing this
map. Never use a matrix's last output or aggregate success as shard evidence.

| Job | Digest input |
| --- | --- |
| `checks`, `tests/{root,packages}/{1,2}`, `native-publication-contracts/{windows,macos}-latest` | No files |
| `published-inputs` | `inputs/` with verified engine, bases and sources |
| `native-pack-locks/<variant>` | `inputs/`, then `native/<variant>/` |
| `disposable-registry-image`, `disposable-probe-inputs` | `inputs/`, then the staged directory named for the job |
| `admission-prepare`, `disposable-publication` | Entire immutable bundle |
| `admission/<one-based group>` | Entire bundle and `packs` in admission order |

Run `python -m scripts.prepare_stable_selection --before <push-base> --bundle
<directory>` after collecting verified inputs and native candidate results.
It writes `plan.json` without verdicts, `previous.json` mapping every catalog
identity to its active version or null, and `selected/{sources,locks}` for
the complete resulting installation. Retain the static wheels and exact lock
bytes of unchanged packs and held releases. Never substitute fresh resolutions
for retained bindings. Only new releases use the native candidate locks.

On the immutable bundle, `scripts.prepare_stable_selection.scan_selection`
stages the selected dependencies before network isolation and checks each
validation wheel on first submission and replay. Run `admission_proof` for
each one-based shard printed by preparation. It admits the affected packs
against the full installation, including retained providers and consumers.
An absent suite is not a passing test. Send each returned proof through that
job's own outputs. The publisher derives the offline gates from the verified
jobs and checks the effective installation again against public API and
static bytes under the writer guard. The trusted native collector must account for
every matrix job before emitting `outputs.outcome`: `complete` on success or
`dependency-conflict` only for isolated unsatisfiable requirements in changed
packs. Any other failure, missing proof or failed shared check stops all writes.
Keep the aggregate red when the result contains `failed: true`.

Every writer, including manual and snapshot paths, must hold `publication_writer`
from preflight through ACTIVE readback inside the existing concurrency group.
Use one operator-controlled POSIX journal with a `registry` file naming the
endpoint, coherent exclusive mkdir/create, atomic rename and durable file and
directory fsync. Never initialize it on a runner. A stale `publishing` guard
requires operator review. Only the reconciling publisher may enter with an
outstanding intent. Pass `registry=None` for a credential-free inspection:
it takes the guard but never submits or changes the durable records.
Never clear an unconfirmed intent to retry: reconcile the exact ACTIVE API
and static bytes first. If they disagree, stop. The returned `submitted`
list distinguishes new requests from already active releases on replay.

When exactly one new release qualifies, inspection returns a `proposal`
binding its name and version to the endpoint, engine, every selected archive
and every effective binding. An exact-one writer must pass the reviewed
string as `allowance` (an empty string fails closed). Only a separately
authorized routine writer omits `allowance`. Both use `publish_main` with the
same protected push, original bundle, direct results and journal. Do not
regenerate a plan to resume a partial release. A rejected submission leaves
an intent for operator reconciliation. Never fall back to the batch CLI.

### CI validates packs without publishing

Pushes, manual runs and snapshots have no registry submission job or registry
credential. Release selection is diagnostic only. Native locks, installed
admission and the isolated publisher and scanner still run. Keep submission
disabled on rollback: restoring the old workflow also restores its writer.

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
