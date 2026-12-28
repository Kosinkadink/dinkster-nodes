# Sampler seed provenance composed with the decode reader

The sampler nodes mark their sampled and denoised outputs with `sampling_noise_seed`, the
seed the node gave the sampler (dinkster-nodes `sampling-noise-seed-provenance-2374`,
a5be95d4511cf907e7e37a1c073fc5f9020b5f2d). The decode nodes read that field and seed the
decoder's noise from it (dinkster-nodes `work/2374-vae-decode-provenance`,
8acb0360baeeef7c04a113be65890ad92722070e, by the owner of dinkster-inference PR 467).

The two branches merge cleanly. `seed_provenance_compose.py` ran on that merged tree, on CPU
on Windows with torch 2.15.0+cpu and no CUDA device visible. The merge was a throwaway
worktree and is not pushed.

## What the run checks

Every sampler path samples a source latent that already carries the stale seed 91. VAE Decode
then decodes the result with a stand-in decoder whose output is only the noise it draws from
the generator it is handed.

| Path | Seeds | Result |
| --- | --- | --- |
| K Sampler, with a negative | 0, 2^64-1, 41 | decode follows the seed, repeats, ignores 91 |
| K Sampler, without a negative | 0, 2^64-1, 41 | same |
| K Sampler (Advanced), `add_noise` disabled | 0, 2^64-1, 41 | same |
| Sampler Custom, `denoised_output` | 0, 2^64-1, 41 | same |
| Sampler Custom Advanced, Random Noise | 0, 2^64-1, 41 | same |
| Sampler Custom Advanced, noise source with `seed = None` | none | field absent, two decodes differ, neither follows 91 |

16 of 16 cases pass (`compose_cpu.json`, `all_ok: true`). In every case the source latent
still carries 91 afterwards and the two decodes leave torch's global stream where it was.

"Follows the seed" means the decoded tensor is bit-identical to
`torch.rand(shape, generator=torch.Generator().manual_seed(seed))` in the decoder's layout.

## What it does not check

- The decoder is a stand-in, not the LTX video VAE or the Stable Audio 3 VAE, and the models
  are the small CPU fixtures of the sampler tests.
- No GPU, no Rust runtime worker, no tiled decode or out-of-memory retry. The reader branch
  has its own tests for cache round trips and retries.
- Transport of the field across a worker process and through the engine cache is checked by
  the tests on the writer branch (seeds 0, 2^64-1 and 41), not here.

## Files

- `seed_provenance_compose.py`: the script. It imports the model fixtures from
  `tests/first_party_runtime`, so that directory and the repository root go on `PYTHONPATH`
  with the `src` directories of the sampling, latent, LTX and helper packages of the merged tree.
- `compose_cpu.json`: its output.
