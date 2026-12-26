# Checking MiniMax H3 reference pruning in an installed environment

`ordinary_install_check.py` runs with the Python of an installed Dinkster
environment, on the CPU, without model weights. It reports the installed versions
and whether pruning works or is refused there, and exits 0 when the environment
behaves as its dinkster-inference version should:

- dinkster-inference 0.1.21 or later has the selector: `CodecOPSD` puts the ratio
  on the video reference only, and the installed library packs fewer reference
  rows, each at its dense position.
- An earlier dinkster-inference has no selector: `CodecOPSD` with a video
  reference stops with "The installed dinkster-inference cannot prune MiniMax H3
  references"; `none`, an absent input, ratio 0 and picture references run.

The text encoder and VAE are stand-ins. The check shows that the installed pack
and the installed library agree on pruning. It does not sample a video.

## Results in `ordinary_install_results/`

Both environments were built on Windows from wheels only, nothing editable, with
`dinkster-minimax` 0.0.41 built from dinkster-nodes
d7779ea9f5fcaab29610517c5ea8cbf1f9e36ce1. Neither is an engine-managed install and
nothing was published to the registry.

| Environment | Engine and inference | Result |
| --- | --- | --- |
| `inference-0.1.21.json` | Engine wheels built from Dinkster 83a0c69a70325b1222fe6d9f4f24cfe2d91e27e2 (pull request 2103), third-party packages from its `uv.lock` with hashes: dinkster-inference 0.1.21, comfy-kitchen 0.2.43, comfy-aimdo 0.6.2 | Pruning works: 14 of 48 reference rows kept at 0.7, kept rows at their dense positions |
| `published-engine-0.0.24.json` | Published Dinkster v0.0.24 wheels and dinkster-inference 0.1.19.dev6412, as the dinkster-nodes lock at that commit fixes them | Pruning is refused with the explicit error; everything else runs |

In the first environment the installed `reference_pruning.py` is byte-identical to
dinkster-inference 23c0b8024ff908ecf01b4eb82d3f0ce9d2c23db7, and that commit's
`tests-unit/minimax_reference_pruning_test.py` with the rows produced by the Rust
selector passes 30 of 30 against the installed wheel.

## Building the environments

```sh
# engine side, in a checkout of Kosinkadink/Dinkster at the commit under test
uv export --frozen --no-dev --extra inference --no-emit-workspace -o engine-requirements.txt
uv build --all-packages --wheel -o wheels/engine

# pack side, in a checkout of Kosinkadink/dinkster-nodes at the commit under test
for pack in dinkster-minimax dinkster-models dinkster-pack-helpers; do
  uv build --package "$pack" --wheel -o wheels/packs
done

uv venv env
uv pip install --python env --require-hashes -r engine-requirements.txt
uv pip install --python env --no-index --find-links wheels/engine --find-links wheels/packs \
  "dinkster[inference]" dinkster-minimax
uv pip check --python env
env/bin/python ordinary_install_check.py
```

## Engine-built installation on the staged engine 0.0.26

`ordinary_install_results/engine-0.0.26-linux-cpu.json` is the same check inside
an installation the engine's own code built, on Linux (WSL 2, Ubuntu 24.04), from
a staged, unreleased engine bundle built from Dinkster
83a0c69a70325b1222fe6d9f4f24cfe2d91e27e2 (release manifest
sha256:c19406ed293f3bba66dcc14bc66089e6364cb996f7c5e06e13bb3f54c82a1274, version
0.0.26). The scripts are in `engine_built_install/`, in order:

1. `02_engine.sh`: `scripts.prepare_admission_engine` lets the supervisor build
   the engine on its published Linux CPU base
   (sha256:e0ffc1560fce24fab06d8e4ff2de0ce6cdc7f7d5f16b618168fe254f2bf561a4).
2. `04_prepare.sh`: `scripts.check_default_pack_admission --candidate-base
   <main> --prepare-output` builds `dinkster-minimax` 0.0.41 from the checkout,
   resolves its dependency lock against that engine and binds the default
   catalog (34 packs read from the public registry, three from the checkout).
3. `05_pack_path.sh`: `dinkster_workers` provisions the pack environment from the
   lock; the check runs with that environment's Python.
4. `06_runtime_rows.sh`: the dinkster-inference fork test with the rows produced
   by the Rust selector, against the library that environment imports.

Result: pruning works. The pack is imported from its own provisioned environment
and dinkster-inference 0.1.21 from the engine generation; the kept rows are the
same as on Windows. Nothing was written to the registry.

`10_landed_engine.sh` repeats all of it in one run against the staged bundle of
landed Dinkster main 09b3c6af2f133a53140d376844bd84a3d68d8d24 (release manifest
sha256:c386b277c5c231ff68c526404bb1323f4664bc40f2e7f192378af21cdc60cdb2, engine
0.0.26, supervisor 0.0.20) with dinkster-nodes
a52b5a076db35b57b497f83b70ff522f0921cc5d. The result,
`ordinary_install_results/engine-09b3c6af-linux-cpu.json`, is the same: pruning
works, and the pack wheel and the kept rows are byte-identical to the first run.

Not covered there:

- The scanner's jailed executable probe (`03_admission.sh` stops at it): the WSL
  distribution has no bubblewrap, and it was not installed.
- Selected pack tests: the repository keeps none for `dinkster-minimax`.
- Sampling. The Linux CPU base runs no model.

## What an ordinary install still has to show

1. The same on a released engine, once one installs dinkster-inference 0.1.21.
2. One GPU run in such an installation with pruning off and at 0.7
   (`node_path_gpu.py` in this directory, or the saved graphs in `workflows/`),
   comparing row counts with the recorded 27,110 and 15,067.
