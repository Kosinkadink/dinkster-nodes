# dinkster-nodes

This repository contains [Dinkster](https://github.com/Kosinkadink/Dinkster)'s
first-party node packs and their [shared helpers](packages/dinkster-pack-helpers/).
To run workflows, start with [Dinkster setup](https://github.com/Kosinkadink/Dinkster/blob/main/docs/install.md#install-from-pip).
Setup obtains compatible default packs and dependency locks from the registry.
You do not need this checkout. Code on `main` can be ahead of published packs.

## Find and update packs

The seven defaults are Core, Media (including Upscale), Utilities, Model Families,
Vision, 3D and Partner Nodes (`dinkster-nodes-remote`). NVIDIA RTX is optional.
Each pack updates as a unit. Node IDs keep their original namespaces: for
example, `dinkster.sampling.k_sampler` belongs to Core.

In the environment where you installed the Dinkster CLI, search the official
registry by pack name or node type. For example, the [Media](packages/dinkster-nodes-media/)
directory is named `dinkster-nodes-media`, but its registry name is `dinkster-media`:

```sh
dinkster pack --registry https://registry.dinkster.org search dinkster-media
```

For an active managed installation, replace `ROOT` with the environment root
and `VERSION` with a published version. Use `install` for an addition or exact
replacement, or `update` for an installed registry pack. Review the proposed
snapshot before confirming. These operations keep the engine and base fixed.

```sh
dinkster pack --root ROOT --registry https://registry.dinkster.org install dinkster-media@VERSION
dinkster pack --root ROOT update dinkster-media
```

For a channel update, review `dinkster update --plan` before `dinkster update`.
See [registry selection and compatibility](https://github.com/Kosinkadink/Dinkster/blob/main/docs/install.md#prepare-compatible-registry-pack-sources)
for the difference between a pack update and a runtime update.

## Write a node

For an independent pack, start with the [pack template](https://github.com/Kosinkadink/dinkster-pack-template)
and [authoring guide](https://github.com/Kosinkadink/Dinkster/blob/main/docs/pack-authoring.md).
For a first-party change, find the pack in [packages](packages/). Follow
`[pack.entry] nodes` in its `dinkster-pack.toml` to the node collection, add
the class there, update the English locale and add tests under that pack's
`tests/`. See [contributor conventions](AGENTS.md) for shared declarations,
type registration, GPU scheduling and version requirements.

## Development

Use Python 3.12+ and [uv](https://docs.astral.sh/uv/). The development
lock selects the same source revision for the engine, API and supervisor. The engine's
`dinkster[inference]` extra selects the inference version for CI. When updating
the development URLs, run `uv lock` and commit the result. Package-only test
wheels do not select a managed release. Set `tool.dinkster.published.engine-release`
to the SHA256 identity of one indexed engine manifest. That manifest pins the
admission artifacts, including each variant's inference, Kitchen and AIMDO wheels.
The `dinkster-api` URL in the same table is for upstream proposal provenance.

From the repository root on Linux:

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

On Windows, set `CUDA_VISIBLE_DEVICES=-1` and `DINKSTER_ACCELERATOR=cpu` before
starting the test interpreter. An empty CUDA mask does not hide Windows GPUs.
CPU test children use the platform's hidden-device mask, and Windows CPU sessions
refuse to run if installed Torch reports any CUDA devices. Environments without
Torch do not need to install it for this check. Explicit GPU test sessions must
use their claimed visibility mask and a non-CPU accelerator setting.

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
.venv-native/bin/python -I -c 'from dinkster_api.v1 import device_reclaimer; import dinkster_model_families.minimax, dinkster_runtime, tokenizers'
```

Keep the engine and API at the locked revision. Two development builds report
0.0.21, but only the paired build provides `device_reclaimer`. Dependency
resolution accepts both. The import check rejects the incompatible build
before worker startup. Verify the hook in the first eligible release before
using a published version in place of the lock.

Prepare the Core and Model Families catalogs and serve them in one isolated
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

For an explicitly authorized atomic publication, use
`python -m scripts.publish_official_set` with `--release`, `--sources`, every
`--base-manifest`, every `--pack-lock`, and a new `--output` directory. It
prepares `set-manifest.json` and `proposed-set.txt` without network access or
credentials. Build the wheels with `scripts.build_official_packs`, not a
generic wheel builder. The selected engine must be indexed before publication;
each member binds its exact commit and release manifest digest, and includes
every engine-supported base, including `linux-cpu`.

After qualification and review, the operator can pass `--publish`,
`--allow-set` with the exact proposal, an existing durable `--journal`, and
`DINKSTER_REGISTRY_TOKEN`. The atomic writer submits one multipart publish set
and saves its receipt before polling. It confirms every candidate, public API
binding, static wheel and static lock before marking the intent complete.
Historical registry names outside the reviewed set remain available. All
successful members activate automatically together; there is no manual hold
after scanning. A rejected set, lost response or missing receipt leaves the
intent blocked for operator reconciliation. Resume a saved receipt with the
same inputs and a new output directory; resume never sends another POST.
This command does not enable hosted submission or replace qualification.

For a local rehearsal, run `uv run --no-sync python -m scripts.select_official_packs
--before <full-base-sha>` to list release candidates. Changed wheel sources count
even without a version bump so immutable-version checks still see them. A new
branch with no base validates the catalog without requesting releases.

`publication_plan(root, before, pack=name)` selects the changed pack and any
changed providers and consumers connected to it, in provider-first order. Omit
`pack` to see all groups. Use `validation` for preparation, never for submission:
it includes reverse consumers and their providers. Shared helper, tooling, engine
or dependency changes require broad validation. Matching project and editable
lock version bumps alone do not. The snapshot workflow still selects all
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

`stable-review` is an inspection job, not a writer. With no
`STABLE_REVIEW_ALLOWANCE` repository variable, ordinary pushes only run stock
checks. A nonempty reviewed allowance enables comparison on an ordinary
protected `main` push. The hosted comparison accepts no credential or journal
and requires the exact proposal. It never derives approval from its own output.
Manual runs, snapshots, other branches and pull requests cannot run it.

`scripts.stable_jobs` takes each platform conclusion and JSON `proof` directly
from `needs`. Only unoccupied admission jobs may be skipped. Re-run the whole
workflow after a failed check: a partial retry mixes attempts and must fail.
Native failures stay red even when a separate group can be inspected. The
probe index uses the retained installation so a held candidate cannot poison it.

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
An unchanged consumer can keep an older library pin if it satisfies the
requirement and the exact wheel is still active. The publisher checks the
library's API record, static index and archive against that pin. New consumers
must bind the selected library version.

On the immutable bundle, `scripts.prepare_stable_selection.scan_selection`
stages the selected dependencies before network isolation and checks each
validation wheel on first submission and replay. Run `admission_proof` for
each one-based shard printed by preparation. It admits the affected packs
against the full installation, including retained providers and consumers.
Before adding test tools, admission imports each installed node entry in the
consumer's provisioned interpreter with only its declared pack dependencies
on the import path. Import failures identify the chain of pack versions and
the consumer's locked library version, even when a newer library is selected.
An absent suite is not a passing test. Send each returned proof through that
job's own outputs. The publisher derives the offline gates from the verified
jobs and checks the effective installation again against public API and
static bytes under the writer guard. The trusted native collector must account for
every matrix job before emitting `outputs.outcome`: `complete` on success or
`dependency-conflict` only for isolated unsatisfiable requirements in changed
packs. Any other failure, missing proof or failed shared check stops all writes.
Keep the aggregate red when the result contains `failed: true`.

Keep Actions hosted and submission disabled. The hosted comparison cannot
authorize a write or clear an intent. A public version lookup returns 404 for
both a missing release and a private candidate. Candidate status requires the
ID returned by submission. If that response is lost, posting identical bytes
after rejection creates another candidate. Never retry on a 404.

For a sole hosted writer, keep the `official-pack-publication` concurrency
group and move the durable guard into Registry before enabling submission.
The existing PostgreSQL store can enforce one outstanding publisher intent.
Reserve it before submission, binding the exact allowance, bundle digest,
push, run and attempt. Preserve the original bundle and direct evidence in
private storage. Link the candidate ID to the intent in the same transaction
that queues it. An authenticated lookup by intent must recover that ID even
after rejection. Require exact ACTIVE API and static readback before closing
the intent; stop for operator review on ambiguity. These operations are not
available in the current API. Keep database and object-store access confined
to Registry. Short-lived CI artifacts cannot provide recovery.

The existing `publish_main` implementation still requires `publication_writer`
from preflight through ACTIVE readback. It uses an operator-controlled POSIX
journal with a `registry` file naming the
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
Every pack must also admit the pinned published engine. For an independent
Stable review, prepare compatible sources and report unmet requirements on
the affected groups. Native jobs and the reviewer evaluate the same committed
provider graph and target manifest. Every variant must agree on the rejection.
Shared changes still require the entire catalog to pass.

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
