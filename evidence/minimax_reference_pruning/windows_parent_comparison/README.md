# Seven Windows test failures compared across the managed admission merge and its parents

The merge of `managed-admission-2374` with main
(cb9b9fd8fe1e609b6630b3be8430be7bfbc2b7d1) fails seven tests on Windows. This
directory records the same seven cases run on each parent, on the same machine,
each in its own checkout with the environment `uv sync --locked --all-packages`
builds from that checkout's `uv.lock`.

| Checkout | Commit | `uv.lock` SHA-256 | Result |
| --- | --- | --- | --- |
| main | 60460798c5019b5b673da00470bd430b4f0047cc | 3de829f603c9b4f3e4365fe89d5e11a0bddd6da49b2d1fb5373e087a72305cc7 | 7 failed |
| managed parent | d19fc27334fe491f14551995794bb17134db041b | 4f04e509e0e3fd57af732c357feaf9f0a1e0d7771b83dbbc291478a489f2b8c3 | 7 failed |
| merge | cb9b9fd8fe1e609b6630b3be8430be7bfbc2b7d1 | 4f04e509e0e3fd57af732c357feaf9f0a1e0d7771b83dbbc291478a489f2b8c3 | 7 failed |

The failure messages are identical in all three, down to the digests and the
numeric differences. No outcome diverges.

Each `seven-cases/<label>/` holds the commit, the lock digest, the lock check,
`uv pip freeze`, the interpreter and library versions, and the full pytest log.
`seven_cases_on_tree.ps1 <checkout> <label>` reproduces one of them.

The 107 third-party distributions are the same versions in all three
environments; only the editable workspace packages differ (MiniMax pack 0.0.41
on main and 0.0.44 on the other two, helper library 0.0.34 and 0.0.43). Python
3.14.10, torch 2.15.0+cpu, numpy 2.5.4, pillow 13.0.0, pytest 9.2.0, Windows 11
build 26300, AMD64 Family 26 Model 68, 12 torch threads,
`CUDA_VISIBLE_DEVICES=""`, `DINKSTER_ACCELERATOR=cpu`.

The failing cases:

- `tests/test_protected_publication.py::test_protected_main_push` (both
  parameters): `PermissionError` when `scripts/protected_publication.py` opens
  the journal directory with `os.open(directory, os.O_RDONLY)`.
- `packages/dinkster-nodes-image/tests/test_image_files.py::test_single_and_folder_loads_budget_decoder_separately_from_retained_pixels`:
  `torch.Size([4, 16, 32])` where `(2, 16, 32)` is expected.
- `packages/dinkster-nodes-video/tests/test_interpolation_loader_torch.py::test_real_checkpoint_loads_exact_weights_and_configuration`:
  `film` and `film-native` fail the source digest check on the fixture
  `tests/fixtures/interpolation/film_net.py.txt`; `rife` and `raw-rife` differ
  from the archived output in 4470 of 12288 elements by at most 8.94e-08 under
  exact comparison.

The cause of the two `film` failures is the checkout, not the code. The fixture
is stored with LF line endings and its stored bytes have the expected SHA-256
e4efa6666846cecb5dc83cb4668410b37b6c4ffae6b08e48b74184bc037c4ab1. This machine's
system Git configuration sets `core.autocrlf=true` and `.gitattributes` has no
rule for `*.py.txt`, so the file is checked out with CRLF line endings
(`git ls-files --eol` reports `i/lf w/crlf`) and hashes to
5778ec1b687f7201e2d7fdd454b3ce3ad12227e45a1cf81f1261112d2f142ff5. The causes of
the image and `rife` failures were not investigated.
