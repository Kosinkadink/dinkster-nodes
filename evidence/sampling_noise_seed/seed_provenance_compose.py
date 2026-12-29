"""Sampler seed provenance composed with the decode reader, on CPU.

Runs from a tree that holds both the sampler writer (sampling-noise-seed-provenance-2374) and
the decode reader (work/2374-vae-decode-provenance). Each sampler node samples a source latent
that carries a stale seed; VAE Decode with a decoder that draws noise then has to follow the
seed of that sampling, repeat on a second decode, and ignore the stale seed. With a noise
source that has no seed the latent is unmarked, and the reader starts the decode's private
stream at 0, so two decodes repeat.

A custom schedule of one sigma runs no step. With noise and a sigma above 0 its samples still
depend on the seed, and the decode has to follow that seed; with the noise disabled or a sigma
of 0 the samples do not depend on the seed, and the decode has to follow the mark the latent
came with.
"""

import json
import sys
from typing import Any

import torch
from dinkster_api.v1 import initialize_inference_process
from dinkster_latent.vae import VAEDecode
from dinkster_sampling import custom_sampling
from dinkster_sampling.noise import RandomNoise
from dinkster_sampling.standard_sampling import KSampler, KSamplerAdvanced
from test_custom_sampling_torch import _RealModel
from test_standard_sampling_torch import _conditioning, _latent, _model

STALE = 91


class NoiseVAE:
    """A decoder whose output is only the noise it draws from the generator it is given."""

    def decode_options(self, seed: int | None = None) -> dict[str, Any]:
        generator = torch.Generator()
        if seed is None:
            generator.seed()
        else:
            generator.manual_seed(seed)
        return {"generator": generator}

    def temporal_compression_decode(self) -> int:
        return 1

    def spacial_compression_decode(self) -> int:
        return 1

    def decode(self, samples: Any, vae_options: Any) -> Any:
        return torch.rand(samples.shape, generator=vae_options["generator"]).movedim(1, -1)


def expected(samples: torch.Tensor, seed: int) -> torch.Tensor:
    return torch.rand(samples.shape, generator=torch.Generator().manual_seed(seed)).movedim(1, -1)


def custom_parts() -> tuple[Any, Any, dict[str, Any]]:
    from dinkster_inference import samplers
    from dinkster_inference.model_patcher import ModelPatcher

    patcher = ModelPatcher(_RealModel(), torch.device("cpu"), torch.device("cpu"))
    patcher.model.current_patcher = patcher
    source = {
        "samples": torch.tensor([[[[2.0, -4.0]]], [[[8.0, 1.0]]]]),
        "sampling_noise_seed": STALE,
    }
    return patcher, samplers, source


def sample(node: str, seed: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The source latent and the node's sampled output."""
    if node in ("k_sampler", "k_sampler_without_negative", "k_sampler_advanced"):
        model, _ = _model()
        source = dict(_latent(), sampling_noise_seed=STALE)
        common = dict(model=model, steps=1, sampler_name="euler", scheduler="normal",
                      positive=_conditioning(), latent_image=source)
        if node == "k_sampler":
            out = KSampler.execute(seed=seed, cfg=1.0, negative=_conditioning(), denoise=1.0, **common)
        elif node == "k_sampler_without_negative":
            out = KSampler.execute(seed=seed, cfg=1.0, denoise=1.0, **common)
        else:
            out = KSamplerAdvanced.execute(
                add_noise="disable", noise_seed=seed, cfg=1.0, negative=_conditioning(),
                start_at_step=0, end_at_step=1, return_with_leftover_noise=False, **common)
        return source, dict(out["LATENT"])
    patcher, samplers, source = custom_parts()
    sigmas = torch.tensor([1.0, 0.0])
    if node == "sampler_custom":
        out = custom_sampling.SamplerCustom.execute(
            model=patcher, add_noise=True, noise_seed=seed, cfg=1.0, positive=[], negative=[],
            sampler=samplers.ksampler("euler"), sigmas=sigmas, latent_image=source)
        return source, dict(out["denoised_output"])
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([], [])
    if seed is None:
        noise: Any = type("Unseeded", (), {
            "seed": None, "generate_noise": lambda self, latent: torch.zeros_like(latent["samples"])})()
    else:
        noise = RandomNoise.execute(noise_seed=seed)["NOISE"]
    out = custom_sampling.SamplerCustomAdvanced.execute(
        noise=noise, guider=guider, sampler=samplers.ksampler("euler"), sigmas=sigmas, latent_image=source)
    return source, dict(out["output"])


def one_sigma(advanced: bool, seed: int, sigma: float, add_noise: bool) -> list[dict[str, Any]]:
    """The sampled and the denoised output of a custom sampler given one sigma."""
    from dinkster_sampling.noise import DisableNoise

    patcher, samplers, source = custom_parts()
    sigmas = torch.tensor([sigma])
    if advanced:
        guider = samplers.CFGGuider(patcher)
        guider.set_conds([], [])
        made = RandomNoise.execute(noise_seed=seed) if add_noise else DisableNoise.execute()
        out = custom_sampling.SamplerCustomAdvanced.execute(
            noise=made["NOISE"], guider=guider, sampler=samplers.ksampler("euler"), sigmas=sigmas,
            latent_image=source)
    else:
        out = custom_sampling.SamplerCustom.execute(
            model=patcher, add_noise=add_noise, noise_seed=seed, cfg=1.0, positive=[], negative=[],
            sampler=samplers.ksampler("euler"), sigmas=sigmas, latent_image=source)
    return [dict(out["output"]), dict(out["denoised_output"])]


def one_sigma_rows(vae: NoiseVAE) -> list[dict[str, Any]]:
    rows = []
    for advanced in (False, True):
        for sigma, add_noise in ((1.0, True), (1.0, False), (0.0, True)):
            seeds = (7, 41)
            outputs = [one_sigma(advanced, seed, sigma, add_noise) for seed in seeds]
            # Whether the seed reached the samples, which is what the mark has to say.
            seed_changes_samples = not all(
                torch.equal(a["samples"], b["samples"]) for a, b in zip(*outputs, strict=True))
            want_seeded = sigma != 0.0 and add_noise
            for seed, pair in zip(seeds, outputs, strict=True):
                wanted = seed if want_seeded else STALE
                fields, follows, repeats = [], [], []
                for sampled in pair:
                    first = VAEDecode.execute(vae=vae, samples=sampled)["IMAGE"]
                    second = VAEDecode.execute(vae=vae, samples=sampled)["IMAGE"]
                    fields.append(sampled.get("sampling_noise_seed"))
                    follows.append(bool(torch.equal(first, expected(sampled["samples"], wanted))))
                    repeats.append(bool(torch.equal(first, second)))
                row = {
                    "node": "sampler_custom_advanced" if advanced else "sampler_custom",
                    "sigmas": [sigma],
                    "noise": add_noise,
                    "seed": seed,
                    "fields": fields,
                    "wanted_field": wanted,
                    "seed_changes_samples": seed_changes_samples,
                    "decode_follows_wanted_seed": all(follows),
                    "decode_repeats": all(repeats),
                }
                row["ok"] = bool(
                    fields == [wanted, wanted] and all(follows) and all(repeats)
                    and seed_changes_samples == want_seeded)
                rows.append(row)
    return rows


def main() -> int:
    initialize_inference_process()
    vae = NoiseVAE()
    rows, failed = [], False
    nodes = ("k_sampler", "k_sampler_without_negative", "k_sampler_advanced", "sampler_custom", "sampler_custom_advanced")
    cases = [(node, seed) for node in nodes for seed in (0, 2**64 - 1, 41)] + [("sampler_custom_advanced", None)]
    for node, seed in cases:
        source, sampled = sample(node, seed)
        global_state = torch.random.get_rng_state()
        first = VAEDecode.execute(vae=vae, samples=sampled)["IMAGE"]
        second = VAEDecode.execute(vae=vae, samples=sampled)["IMAGE"]
        untouched = bool(torch.equal(global_state, torch.random.get_rng_state()))
        stale = expected(sampled["samples"], STALE)
        row = {
            "node": node,
            "seed": seed,
            "field": sampled.get("sampling_noise_seed"),
            "source_field_after": source.get("sampling_noise_seed"),
            "decode_ignores_stale_seed": not torch.equal(first, stale),
            "decodes_leave_global_stream": untouched,
        }
        if seed is None:
            row["field_absent"] = "sampling_noise_seed" not in sampled
            row["decode_repeats"] = bool(torch.equal(first, second))
            row["decode_starts_at_zero"] = bool(torch.equal(first, expected(sampled["samples"], 0)))
            ok = row["field_absent"] and row["decode_repeats"] and row["decode_starts_at_zero"]
        else:
            row["decode_follows_seed"] = bool(torch.equal(first, expected(sampled["samples"], seed)))
            row["decode_repeats"] = bool(torch.equal(first, second))
            ok = row["field"] == seed and type(row["field"]) is int and row["decode_follows_seed"] and row["decode_repeats"]
        row["ok"] = bool(ok and untouched and row["source_field_after"] == STALE and row["decode_ignores_stale_seed"])
        failed |= not row["ok"]
        rows.append(row)
    single = one_sigma_rows(vae)
    failed |= not all(row["ok"] for row in single)
    print(json.dumps({"all_ok": not failed, "rows": rows, "one_sigma_rows": single}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
