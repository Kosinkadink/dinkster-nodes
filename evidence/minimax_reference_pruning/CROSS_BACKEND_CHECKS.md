# MiniMax H3 reference pruning: saved-graph checks on a Python and a Rust install

For Kosinkadink/comfy-vibe-station#2374. One saved reference-to-video graph in
two variants, run on a Python install and a Rust install of the same combined
packs on one host. Evidence only; nothing here is for merge.

## Files

- `workflows/h3-reference-pruning-none.json`: Reference optimization `none`.
- `workflows/h3-reference-pruning-codecopsd-0p7.json`: Reference optimization
  `CodecOPSD`, prune ratio 0.7.
- `reference_frames_probe.py`: prints the hash of the frames the reference node
  builds from the clip. CPU only, loads no model.

The two graphs differ only in the reference node's choice, the prune ratio, the
lineage, the title and the save prefix. They were written from the format of the
pack template `h3-continue-rounds.json` and the engine's rule for stored keys
(`reference_optimization.prune_ratio`, member `ref_video_0` of `ref_videos`).
Node types, stored values, link ends, and that every required choice is stored
were checked against the node declarations of dinkster-nodes
`f899193ce01eaf63d96d8bc80f7d5c4b19e79f84`. The Load Video node stores its
`frames` choice as `off`; the engine refuses the graph without it.

Admission, as recorded on X570 with the five input files present (dinkster-nodes
`f899193ce01eaf63d96d8bc80f7d5c4b19e79f84`, engine `7bc98077`) and not repeated
on SidePC: `dinkster workflow check` passes with no diagnostics on a Rust install
and on a Python install. Semantic hashes `1140ed9dba14d8c1` (none) and
`bff1f269ce96e245` (CodecOPSD 0.7), equal across the two installs. On another
host, run the check first all the same. If it refuses a stored key, rebuild only
that part in the editor, save, and report what changed.

The comparison of the four videos those installs saved is in `x570_results/`,
made by `compare_saved_videos.py` and `compare_saved_audio.py`.

When a model file the graph names is not in the library, the check answers only
"The engine could not read this file." and names no node. Confirm the five files
under Inputs are present before reading that answer as a fault in the graph.

## Graph

Load Diffusion Model -> Execution Preferences (backend auto) -> K Sampler
(seed 2374, 20 steps, cfg 1, res_multistep, simple, denoise 1, no negative).
Load CLIP (type minimax) and Load VAE (video) -> MiniMax H3 Reference to Video
(480 x 832, length 56, ref_image_size match, one video reference from Load
Video) -> K Sampler positive and latent. K Sampler -> VAE Decode and VAE Decode
Audio -> Create Video (24 fps) -> Save Video.

Prompt: `The woman from <Video 1> holds a pineapple in a bright kitchen, smiles at the camera and says hello.`

## Inputs

Use files already on the host. Do not download or copy weights.

| Input | File | Identity |
|---|---|---|
| Reference clip | `input/woman_holding_the_pipeapple.mp4` from Comfy-Org/workflow_templates | SHA-256 `460e683a01a0ead2685ffa4ce37eb90be6e48f30ed858d66c3bf0d57f0a38707`, blake3 `145f175c342366e9797885b5fb74cae56e3e9ccd837b4c84abc84e460e1993fd`, 29,056,361 bytes |
| Diffusion model | `minimax_h3_ref2va_pruned_int8_convrot.safetensors` | SHA-256 `9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779`, blake3 `1c0f78d76938b48b6916bd40f4b87a677abb2fdc80e56594e11bd12152eb4a65`, 20,970,379,616 bytes |
| Text encoder | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | as in the pack template, blake3 `8f0310d5...eee4` |
| Video VAE | `minimax_h3_video_vae_int8_convrot.safetensors` | as in the pack template, blake3 `2ee6ea13...93eb` |
| Audio VAE | `minimax_h3_audio_vae_fp32.safetensors` | as in the pack template, blake3 `b39ce3a8...6543` |

The diffusion model must be a reference-to-video (ref2va) checkpoint. If that
exact file is not on the host, stop and report it; do not substitute a
first-and-last-frame checkpoint. If a model selection has to be picked again
because the library names it differently, pick the same file on both installs
and report its name and digest.

## GPU power limits on the host

The user allows runs on this host only with every GPU limited to 350 W. Before
each run, read the limits:

    nvidia-smi --query-gpu=index,uuid,name,power.limit,enforced.power.limit --format=csv

Stop, and start nothing, if a limit is above 350 W on any GPU or cannot be read.
Record the output with each run. Timings taken at another limit are a separate
series and are not compared with these. Run nothing else on the host that is
being timed.

## Checks

Do each on the Python install and on the Rust install.

1. Admission: `dinkster workflow check` on both files. Report the semantic hash
   of each. Expected: equal across the two installs for the same file, different
   between the two files.
2. Persisted choice: open each file in the editor, save, reopen. Report what the
   reference node shows (expected `none`, and `CodecOPSD` with 0.7) and the
   semantic hash after the save. Separately, open the `none` graph, switch the
   choice to `CodecOPSD` without typing a ratio, and report the ratio shown
   (expected 0.7, the default).
3. Reference frames: `python reference_frames_probe.py <clip>` with each
   install's interpreter. Expected `frames_shape` [56, 1408, 736, 3]. The two
   installs must print the same `frames_sha256`. On SidePC (Windows) it is
   `cb5f691ff52aba6b09e77b7893c3ed39c3acffc3bda2914c7950826f890d3692`; report
   whether the host matches that too.
4. Run both files, one at a time, alone on the GPU. For each of the four runs
   report:
   - dispatch: what shows the run sampled on that backend (engine or worker log
     line, route name);
   - token counts, as far as the backend exposes them: text rows, reference rows
     before and after pruning, total sequence rows. Python on SidePC: 3,090 text
     rows, 17,204 reference rows of which 5,161 are kept at 0.7, 27,110 total
     rows disabled and 15,067 at 0.7 (measured with the fp16 video VAE; the counts
     follow from shapes, not from the VAE file). If a backend exposes none of
     these, say so;
   - sampling time, and total time, from the engine's own record;
   - the saved file's path and SHA-256.
5. Pruning took effect: at 0.7 sampling is expected to be clearly faster than
   disabled on both backends (2.4 to 2.6 times on the Python runs so far). A Rust
   run at 0.7 that takes as long as the disabled run means the ratio did not
   reach the sampler.
6. Refusals are not expected in these four runs. Report any, verbatim.

## What to send back

The four saved videos, the two files as saved by the editor if they differ from
these, and the logs or records the numbers above were read from, in one
directory whose path is named in the reply. Latents are not needed. The decoded
videos are compared afterwards: Python against Rust at each setting, and disabled
against 0.7 on each backend.

These are single correctness runs on one host. They support no timing claim
beyond check 5.
