# Partner Nodes (`dinkster-nodes-remote`)

Partner Nodes is the [Dinkster](https://github.com/Kosinkadink/Dinkster) client
for nodes that run on partner services. The pack contains no node
implementations: it loads a catalog from the Dinkster gateway and exposes each
entry as a `dinkster.remote.*` node. The pack name is `dinkster-nodes-remote`,
and the editor shows it as Partner Nodes. It is one of the seven default packs.

[Installing or updating the pack](../../README.md#find-and-update-packs)
does not grant service access. An empty catalog can leave the pack installed
with no visible nodes. Check the selected service environment and sign-in
before reinstalling. Running a remote node can send input assets to the gateway.

## What the client does

The [manifest](../../packages/dinkster-nodes-remote/dinkster-pack.toml) and [client tests](../../packages/dinkster-nodes-remote/tests/test_remote_nodes.py)
describe this checkout. Available operations depend on the installed engine,
pack and service. The client loads the
current `NodeSchema` catalog, exposes valid `dinkster.remote.*` nodes, uploads
asset inputs, submits authenticated jobs, forwards progress and previews, and
verifies downloaded output digests before adding them to Dinkster's asset vault.

Public catalogs are cached under the pack scratch directory and bound to their
catalog endpoint. Cache files are separated by expected environment and endpoints,
so switching between production and QA preserves each public catalog independently.
Authenticated catalogs are kept only in memory, never persisted,
and discarded when the bearer changes. Startup continues with the matching public
cache, or an empty remote pack, if discovery is unavailable. Each catalog request
selects gateway schema wire 2 independently of the editor and reads the current bearer file.
Signed-in discovery uses the gateway's verified project context without decoding
JWT authority in the client. Policy-filtered schema changes trigger an atomic
worker reload even when the public catalog epoch is unchanged. Malformed entries
are skipped without hiding valid entries.

The engine supplies resolved addresses from its service table and the expected
`DINKSTER_REMOTE_ENVIRONMENT`. Before catalog discovery, the pack checks the
unauthenticated gateway environment document. A mismatch or unavailable document
disables remote nodes, including cached nodes; a subsequent valid document permits
recovery. QA invocation errors explicitly name QA services.

## Configuration

`dinkster-serve` accepts:

```text
--remote-catalog-base URL
--remote-gateway-base URL
--remote-auth-token-file PATH
--remote-catalog-poll-interval SECONDS
```

The equivalent environment variables are `DINKSTER_REMOTE_CATALOG_BASE`,
`DINKSTER_REMOTE_GATEWAY_BASE`, `DINKSTER_REMOTE_AUTH_TOKEN_FILE`, and
`DINKSTER_REMOTE_CATALOG_POLL_INTERVAL`. The gateway base defaults to the catalog
base. The engine uses the selected services when no override is set. Pass
`--remote-catalog-base ""` to disable discovery explicitly. Job polling
defaults to one second for image nodes and five seconds for
video nodes; `DINKSTER_REMOTE_IMAGE_POLL_INTERVAL` and
`DINKSTER_REMOTE_VIDEO_POLL_INTERVAL` override those intervals. The bearer token
file is read for each invocation so session rotation does not require
restarting the pack. With the host-supplied `DINKSTER_REMOTE_RUN_TOKEN_DIRECTORY`,
catalog discovery is anonymous and execution reads only the token named by the
SHA-256 of the host invocation's job reference. Project-run tokens are reread
before uploads, submissions, retries, polling and cancellation. Missing run
context or credentials never falls back to an install-wide token. Without a
token, schemas remain visible and invocation fails with a sign-in error.
Credential files and direct configuration accept only plain RFC 6750 bearer
tokens. Structured credentials, including `dinkster.partner-run/1` documents,
are refused before network use; the pack does not implement their signing
protocol. Catalog and result-download requests also stop if the active
credential becomes invalid.

## Partner operations

An engine-bound partner operation uses a separate path without reading bearer
files. The engine owns the destination, run authority and stable invocation
identity. The worker can submit its invocation, poll or cancel its job, and
transfer bounded input and output media chunks. Output and preview descriptors
carry digest, size and descriptive metadata only; the engine retains gateway
download URLs and serves verified bytes through invocation-bound digest/offset
reads. A URL-bearing descriptor is refused on this path, so the paired engine
must provide private media descriptors. Refusal never falls back to bearer
authentication. Engines without that negotiated interface cannot execute a
partner-authorized run; ordinary bearer HTTP downloads remain unchanged.

`DINKSTER_REMOTE_PARTNER_MODE` optionally selects `fake` or `real` through the
job submission's `X-Dinkster-Partner-Mode` header. When unset, no override is sent:
QA gateway defaults to fake and production defaults to real. Production refuses
explicit fake jobs. `DINKSTER_REMOTE_FAKE_OUTCOME` optionally selects `success`,
`fail`, `timeout`, or `slow` through `X-Dinkster-Fake-Outcome`; it requires effective
fake mode (explicit fake, or an unset mode under QA). Invalid values fail pack
configuration. Both controls are read at process startup, not from node inputs,
and are sent only on job submissions, including retries. They do not change the
catalog, project or saved workflow and never grant real-partner permission.

## Credits

The nodes this pack shows come from the gateway catalog. See
[Credits](../../CREDITS.md) for the other packs.
