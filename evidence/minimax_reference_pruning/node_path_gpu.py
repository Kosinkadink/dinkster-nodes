"""MiniMax H3 reference pruning through the node pack on a GPU, disabled and at 0.7.

Records timing, sequence lengths and latents.

Runs the stock reference-to-video graph on the Python backend by calling the real
node classes in one process: Load CLIP, Load VAE, Load Video, MiniMax H3 Reference
to Video, Load Diffusion Model, RandomNoise, BasicGuider, BasicScheduler,
KSamplerSelect and SamplerCustomAdvanced. It is a component run in the nodes
development environment, not a run through the engine server or a saved workflow.

The latents it saves have the layout the library-level script
(dinkster-inference evidence/minimax_reference_pruning/h3_reference_pruning_repro.py)
reads in its decode stage, so the same decode and comparison apply to both.
"""

import argparse
import gc
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROMPT = (
    "The woman from <Video 1> holds a pineapple in a bright kitchen, "
    "smiles at the camera and says hello."
)
WIDTH, HEIGHT, LENGTH = 480, 832, 56
STEPS = 20
RATIO = 0.7


def log(*parts):
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


class Files:
    """Local files as the asset references the loader nodes take."""

    def __init__(self):
        self.paths = {}

    def asset(self, path):
        from dinkster_api.v1 import LocalAssetRef
        from dinkster_assets.model import local_file_signature

        signature = local_file_signature(path.stat(), path)
        self.paths[str(path)] = path, signature
        return LocalAssetRef(str(path), path.name, path.stat().st_size, path.name, resolver=self)

    def resolve_local(self, key):
        return self.paths[key]

    def reconcile_local(self, key):
        return None


def granted_vae(path, snapshot):
    """Load VAE admits only a file in a granted model/vae folder; grant the file's own folder."""
    from dinkster_assets import MountDef, MountTable

    mounts = MountTable(snapshot)
    mounts.add(MountDef(id="vae", path=path.parent), kind="model/vae")
    os.environ["DINKSTER_MOUNTS_SNAPSHOT"] = str(snapshot)
    return mounts.bind_name(path.name, "model/vae")


def only(outputs, name):
    if name not in outputs:
        raise KeyError(f"expected output {name!r}, node returned {sorted(outputs)}")
    return outputs[name]


def main(options):
    import torch
    from dinkster_api.v1 import (
        Item,
        Members,
        Record,
        initialize_inference_process,
        video_from_source,
    )
    from dinkster_minimax.minimax_h3_reference import MiniMaxH3ReferenceToVideo, _video_pixels
    from dinkster_models.model_file_loaders import CLIPLoader, UNETLoader
    from dinkster_models.model_selections import VAELoader
    from dinkster_pack_helpers.sampling_boundary import to_runtime
    from dinkster_sampling.cfg_guiders import BasicGuider
    from dinkster_sampling.custom_sampling import SamplerCustomAdvanced
    from dinkster_sampling.noise import RandomNoise
    from dinkster_sampling.sampler_factories import KSamplerSelect
    from dinkster_sampling.sigma_schedulers import BasicScheduler
    from dinkster_video.video_load import LoadVideo

    initialize_inference_process()
    import dinkster_inference.ldm.minimax.model as minimax_model
    import dinkster_minimax

    out = options.out
    out.mkdir(parents=True, exist_ok=True)
    results = {
        "level": "node classes called in one process, Python backend",
        "library": minimax_model.__file__,
        "pack": dinkster_minimax.__file__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "width": WIDTH,
        "height": HEIGHT,
        "length": LENGTH,
        "seed": options.seed,
        "steps": STEPS,
        "ratio": RATIO,
        "runs": [],
    }
    log("library", minimax_model.__file__, "pack", dinkster_minimax.__file__)

    def save():
        (out / "results_node_path.json").write_text(json.dumps(results, indent=1), encoding="ascii")

    # Records the packed sequence length of every layout the model builds.
    seq_lens = []
    original_init = minimax_model.PackedLayout.__init__

    def recording_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        seq_lens.append(int(self.seq_len))

    minimax_model.PackedLayout.__init__ = recording_init

    files = Files()
    with torch.no_grad():
        clip = only(
            CLIPLoader.execute(clip_name=files.asset(options.text_encoder), type="minimax"), "CLIP"
        )
        vae = only(
            VAELoader.execute(vae_name=granted_vae(options.video_vae, out / "mounts.json")), "VAE"
        )
        video = only(
            LoadVideo.execute(file=video_from_source(options.reference.read_bytes())), "video"
        )
        # The node's own resize of the reference, kept so the decode stage can draw it.
        reference = _video_pixels(video, LENGTH)
        results["reference_sha256"] = hashlib.sha256(reference.tobytes()).hexdigest()
        torch.save({"reference_u8": reference}, out / "cond.pt")
        log("reference frames", reference.shape, "sha256", results["reference_sha256"])

        conditionings = {}
        for name, choice in (
            ("dense", Record("none", {})),
            ("pruned", Record("CodecOPSD", {"prune_ratio": RATIO})),
        ):
            start = time.perf_counter()
            outputs = MiniMaxH3ReferenceToVideo.execute(
                clip=clip,
                vae=vae,
                prompt=PROMPT,
                width=WIDTH,
                height=HEIGHT,
                length=LENGTH,
                ref_image_size="match",
                reference_optimization=choice,
                ref_images=Members(()),
                ref_videos=Members((Item("ref_video_0", video),)),
                ref_video_audios=Members(()),
                ref_audios=Members(()),
            )
            positive, latent = only(outputs, "positive"), only(outputs, "LATENT")
            blocks = positive[0][1]["minimax_refs"]
            conditionings[name] = positive, latent
            results[f"reference_node_{name}"] = {
                "seconds": time.perf_counter() - start,
                "text_rows": int(positive[0][0].shape[1]),
                "blocks": [
                    {
                        "kind": b["kind"],
                        "latent": list(b["latent"].shape),
                        "sparse_prune_ratio": b.get("sparse_prune_ratio"),
                    }
                    for b in blocks
                ],
            }
            log("reference node", name, results[f"reference_node_{name}"])
            save()
        dense_text, pruned_text = conditionings["dense"][0][0][0], conditionings["pruned"][0][0][0]
        dense_ref = conditionings["dense"][0][0][1]["minimax_refs"][0]["latent"]
        pruned_ref = conditionings["pruned"][0][0][1]["minimax_refs"][0]["latent"]
        results["choices_share_text_and_reference"] = bool(
            torch.equal(dense_text, pruned_text) and torch.equal(dense_ref, pruned_ref)
        )
        del clip, vae, video
        gc.collect()

        model = only(
            UNETLoader.execute(unet_name=files.asset(options.dit), weight_dtype="default"), "MODEL"
        )
        sampler = only(KSamplerSelect.execute(sampler_name="res_multistep"), "SAMPLER")

        def run(label, name, steps):
            positive, latent = conditionings[name]
            guider = only(BasicGuider.execute(model=model, conditioning=positive), "GUIDER")
            sigmas = only(
                BasicScheduler.execute(model=model, scheduler="simple", steps=steps, denoise=1.0),
                "SIGMAS",
            )
            noise = only(RandomNoise.execute(noise_seed=options.seed), "NOISE")
            seq_lens.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            outputs = SamplerCustomAdvanced.execute(
                noise=noise, guider=guider, sampler=sampler, sigmas=sigmas, latent_image=latent
            )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            samples = to_runtime(only(outputs, "output")["samples"])
            parts = [t.detach().cpu() for t in samples.unbind()]
            record = {
                "label": label,
                "ratio": RATIO if name == "pruned" else 0.0,
                "steps": steps,
                "total_seconds": seconds,
                "seconds_per_step": seconds / steps,
                "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
                "sequence_lengths": sorted(set(seq_lens)),
                "latent_shapes": [list(t.shape) for t in parts],
                "latent_sha256": hashlib.sha256(
                    b"".join(t.numpy().tobytes() for t in parts)
                ).hexdigest(),
            }
            results["runs"].append(record)
            save()
            log(
                label,
                "total",
                round(seconds, 1),
                "per step",
                round(seconds / steps, 2),
                "peak MiB",
                round(record["peak_allocated_mib"]),
                "seq",
                record["sequence_lengths"],
                "sha256",
                record["latent_sha256"][:16],
            )
            return parts

        # The first call also loads the model, so both kinds are warmed before the timed runs.
        run("warmup-dense", "dense", 2)
        run("warmup-pruned", "pruned", 2)
        for i in range(1, options.pairs + 1):
            for name in ("dense", "pruned"):
                torch.save(run(f"{name}-{i}", name, STEPS), out / f"latent_{name}_{i}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--text-encoder", type=Path, required=True)
    parser.add_argument("--video-vae", type=Path, required=True)
    parser.add_argument("--dit", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2374)
    parser.add_argument(
        "--pairs", type=int, default=3, help="Alternating disabled / 0.7 pairs after the warm-up"
    )
    arguments = parser.parse_args()
    # The library parses its own arguments only when asked; keep ours out of its way.
    sys.argv = sys.argv[:1]
    main(arguments)
