# Sampler seed provenance composed with the decode reader

The sampler nodes mark their sampled and denoised outputs with `sampling_noise_seed`, the
seed the node gave the sampler (dinkster-nodes `sampling-noise-seed-provenance-2374`,
967558e2b5736d4165091e60593b7767a804b1e9). The decode nodes read that field and seed the
decoder's noise from it (dinkster-nodes `work/2374-vae-decode-provenance`,
cfee2e5b42d1a61385b1dcc088ef8206f917d52b, by the owner of dinkster-inference PR 467).

The two branches merge cleanly (tree e2cd86a38b2c92659b901005a5cc13ebdb1c5bc6).
`seed_provenance_compose.py` ran on that merged tree, on CPU on Windows with torch 2.15.0+cpu
and no CUDA device visible. The merge was a throwaway worktree and is not pushed.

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
| Sampler Custom Advanced, noise source with `seed = None` | none | field absent, decode starts its stream at 0 and repeats, does not follow 91 |

16 of 16 cases pass (`compose_cpu.json`, `rows`). In every case the source latent still
carries 91 afterwards and the two decodes leave torch's global stream where it was.

"Follows the seed" means the decoded tensor is bit-identical to
`torch.rand(shape, generator=torch.Generator().manual_seed(seed))` in the decoder's layout.

## One sigma

A custom schedule of one sigma runs no step, but the library sampler still adds the initial
noise scaled by that sigma. Sampler Custom and Sampler Custom Advanced are run with seeds 7
and 41 over the latent marked 91, and both `output` and `denoised_output` are decoded.

| Schedule | Noise | Samples differ between seeds 7 and 41 | Mark on the result | Decode follows |
| --- | --- | --- | --- | --- |
| `[1.0]` | enabled | yes | the seed of the run | the seed of the run |
| `[1.0]` | disabled (`add_noise` off, Disable Noise) | no | 91, as it came | 91 |
| `[0.0]` | enabled | no | 91, as it came | 91 |

12 of 12 rows pass (`compose_cpu.json`, `one_sigma_rows`): the mark says a seed exactly when
that seed reached the samples. The rule in the nodes does not compare samples; the script does,
as its independent check.

With the writer before this rule (0e6547ed9a457da0129c720cdb09a4e51e88671c, same reader and
script) the four rows with `[1.0]` and noise fail: the samples differ between the seeds while
both results carry 91 and decode from 91 (`compose_cpu_writer_0e6547ed.json`, 8 of 12).

Why sigma 0 is exact: at a first sigma of 0 every `noise_scaling` in
`dinkster_inference/model_sampling.py` (65e50087) returns the latent alone. Those that use the
noise multiply it by the first sigma, and two return the latent whatever the sigma. The one
other factor, `sqrt(1 + sigma^2)` under `max_denoise`, is chosen only when the first sigma is
at or above the model's largest sigma.

Where the rule still writes a seed that did not change the result:

- a noise source of another pack that returns zeros (only the first-party Disable Noise source
  is known to give none);
- a sampler object of another pack that ignores the noise it is handed for one sigma;
- the model types `IMG_TO_IMG_FLOW` and `IMG_TO_IMG_VELOCITY`, whose noise scaling returns the
  latent. Their schedules with steps are marked the same way.

These three stay as they are. The mark records the seed a sampling ran with, not that the seed
changed any value, and the nodes compare no tensors, keep no list of model types and assume
nothing about sources of other packs. Schedules with steps are always marked, whatever the
initial noise scaling does.

### What the sampler hands back for one sigma

The question was whether something the shared sampler already returns could tell a node that
the initial noise went unused. Nothing does:

- `CFGGuider.sample`, `sample` and `sample_custom` return the latent tensor and nothing else.
- `KSAMPLER.sample` calls the callback from the sampler function's step loop, which runs
  `len(sigmas) - 1` times: never for one sigma. The denoised output of the custom nodes is
  then the output itself.
- `noise_scaling` is called inside `KSAMPLER.sample` and its result is passed on as the
  starting latent. Whether it read the noise is visible only by comparing tensors or by
  knowing the model type.

Read in dinkster-inference main fc85b262266f3ee95d6ef6309ab4977530e9ef5d (`samplers.py`,
`model_sampling.py`, `sample.py`); the scaling classes and `KSAMPLER.sample` are the same
text in the 0.1.19.dev6412 build the probe ran on.

`one_sigma_shared_result/one_sigma_unused_noise_cpu.py` runs the shared guider and both custom
nodes on the writer at 967558e2b5736d4165091e60593b7767a804b1e9 with each library noise scaling,
schedules `[0.5]` and `[0.5, 0.25]`, seeds 7 and 41, over a latent marked 91
(`shared_result_cpu.txt`, `shared_result_cpu.json`):

| Noise scaling | Sigmas | Return type | Callback calls | Result differs between seeds | Mark |
| --- | --- | --- | --- | --- | --- |
| `EPS`, `CONST`, `COSMOS_RFLOW` | one | `Tensor` | 0 | yes | the seed of the run |
| `IMG_TO_IMG_FLOW`, `IMG_TO_IMG_VELOCITY` | one | `Tensor` | 0 | no | the seed of the run |
| `EPS`, `CONST`, `COSMOS_RFLOW` | two | `Tensor` | 1 | yes | the seed of the run |
| `IMG_TO_IMG_FLOW`, `IMG_TO_IMG_VELOCITY` | two | `Tensor` | 1 | no | the seed of the run |

For one sigma the rows of the two groups differ only in the tensor values. The comparison
between seeds is the probe's; the nodes do not make it. The probe's model is the small CPU
fixture with the library's scaling class in place, an Euler sampler and no real checkpoint.

## What it does not check

- The decoder is a stand-in, not the LTX video VAE or the Stable Audio 3 VAE, and the models
  are the small CPU fixtures of the sampler tests (noise scaling that adds sigma times the noise, latent format scale 3).
- No GPU, no Rust runtime worker, no tiled decode or out-of-memory retry. The reader branch
  has its own tests for cache round trips and retries.
- Transport of the field across a worker process and through the engine cache is checked by
  the tests on the writer branch (seeds 0, 2^64-1 and 41), not here.

## Files

- `seed_provenance_compose.py`: the script. It imports the model fixtures from
  `tests/first_party_runtime`, so that directory and the repository root go on `PYTHONPATH`
  with the `src` directories of the sampling, latent, LTX and helper packages of the merged tree.
- `compose_cpu.json`: its output on the merged tree.
- `compose_cpu_writer_0e6547ed.json`: its output with the sampling package of 0e6547ed in
  place of the merged tree's, everything else the same.
- `one_sigma_shared_result/`: the probe of what the shared sampler returns for one sigma, and
  its output. It defines its own model, so it needs only the sampling pack and the library
  installed.
