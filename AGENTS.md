# dinkster-nodes guidance

Setup, check commands, and publication rules are in [README.md](README.md).

## Where things go

Each entry names the one place for a kind of change and the test that fails when
it is put somewhere else.

- **A node:** a class in its pack under `packages/dinkster-nodes-<pack>/src/`,
  listed in the collection the pack's `dinkster-pack.toml` names as
  `[pack.entry] nodes`. `tests/test_first_party_node_ids.py` loads every pack's
  catalog and compares each node's English name in `locales/` with its
  declaration.
- **A node's inputs and outputs:** built with `dinkster_pack_helpers.declarations`
  and the type constants in `dinkster_pack_helpers.declaration_types`. Add a
  missing helper or constant there; do not define a copy in a pack.
  `tests/test_shared_declaration_helpers.py` fails on a pack-local redefinition.
- **Code two packs need:** `packages/dinkster-pack-helpers`, which registers no
  nodes and owns no types. `tests/test_cross_file_copies.py` fails when two
  source files carry the same 10 or more logical lines.
- **A value type:** registered by the function the pack's manifest names as
  `[pack.entry] types`. Image, mask, latent, audio, video, and SVG types belong
  to the engine: call its registration helpers (`register_media_types` and the
  like) and never call `TypeRegistry.register` for them from pack code.
  `tests/test_first_party_bulk_types.py` checks this for every pack and also that
  bulk types state their size, which is what lets a worker keep an output in
  place.
- **A node that uses the GPU:** declares `occupies=("gpu",)` and is added to
  `EXPECTED_GPU_NODE_TYPES` in `tests/test_gpu_occupies_contract.py`.
- **A pack that plans reservations:** names `[pack.entry] consumers` and returns
  the helper library's `native_memory.consumers()` from it, so the engine sees the
  shared native pool change during that pack's calls.
  `tests/test_native_pool_reporting.py` fails a planning pack that does not.
- **Tests:** one pack's behavior in `packages/<pack>/tests`; rules that hold
  across packs in the root `tests/`.

A pack or the helper library whose published bytes change needs a version bump,
and a pack that needs the new helper raises its `dinkster-pack-helpers` floor.
The publisher refuses changed bytes under an existing version.
