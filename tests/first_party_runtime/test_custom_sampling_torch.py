"""CPU behavior for native custom sampler nodes."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from dinkster_sampling import custom_sampling

from tools.cpu_environment import CPU_CUDA_VISIBLE_DEVICES

# Expected values are hand-derived from the explicit fixture tensors, masks,
# and linear model/noise transforms below, not recorded ComfyUI outputs.


class _LatentFormat:
    latent_channels = 1
    latent_dimensions = 2
    spacial_downscale_ratio = 8
    temporal_downscale_ratio = 1

    def fix_empty_latent(self, samples: torch.Tensor) -> torch.Tensor:
        return samples


class _ModelSampling:
    sigma_max = 1.0

    def noise_scaling(
        self, sigma: torch.Tensor, noise: torch.Tensor, latent: torch.Tensor, _maximum: bool
    ) -> torch.Tensor:
        return latent + noise * sigma

    def inverse_noise_scaling(self, _sigma: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        return samples


class _RealModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(()))
        self.latent_format = _LatentFormat()
        self.model_sampling = _ModelSampling()

    def get_dtype(self) -> torch.dtype:
        return torch.float32

    def get_writable_model(self, *_args: object) -> None:
        return None

    def get_model_object(self, name: str) -> object:
        return getattr(self, name)

    def memory_required(self, *_args: object, **_kwargs: object) -> int:
        return 0

    def extra_conds(self, **_kwargs: object) -> dict[str, object]:
        return {}

    def scale_latent_inpaint(self, **values: torch.Tensor) -> torch.Tensor:
        return values["latent_image"]

    def process_latent_in(self, samples: torch.Tensor) -> torch.Tensor:
        return samples

    def process_latent_out(self, samples: torch.Tensor) -> torch.Tensor:
        return samples * 3

    def apply_model(
        self, samples: torch.Tensor, _sigma: torch.Tensor, **_kwargs: object
    ) -> torch.Tensor:
        return torch.tensor([[[[3.0, -7.0]]], [[[11.0, 5.0]]]], dtype=samples.dtype)


def test_sampler_custom_uses_actual_cpu_cfg_guider_and_sampler() -> None:
    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()
    from dinkster_inference import samplers
    from dinkster_inference.model_patcher import ModelPatcher

    patcher = ModelPatcher(_RealModel(), torch.device("cpu"), torch.device("cpu"))
    patcher.model.current_patcher = patcher
    output = custom_sampling.SamplerCustom.execute(
        model=patcher,
        add_noise=False,
        noise_seed=99,
        cfg=1.0,
        positive=[],
        negative=[],
        sampler=samplers.ksampler("euler"),
        sigmas=torch.tensor([1.0, 0.0]),
        latent_image={
            "samples": torch.tensor([[[[2.0, -4.0]]], [[[8.0, 1.0]]]]),
            "batch_index": [6, 2],
            "noise_mask": torch.tensor([[[[1.0, 0.0]]]]),
            "origin": "real-cpu",
        },
    )
    assert output["output"]["batch_index"] == [6, 2]
    assert output["output"]["origin"] == "real-cpu"
    expected_masked = torch.tensor([[[[0.0, -12.0]]], [[[0.0, 3.0]]]])
    torch.testing.assert_close(output["output"]["samples"], expected_masked)
    torch.testing.assert_close(output["denoised_output"]["samples"], expected_masked)


@pytest.mark.parametrize("source_kind", ("generator", "tensor", "noncallable", "uninspectable"))
def test_external_noise_continues_its_call_stream_or_uses_tensor_fallback(
    source_kind: str,
) -> None:
    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()
    from dinkster_inference.model_patcher import ModelPatcher

    patcher = ModelPatcher(_RealModel(), torch.device("cpu"), torch.device("cpu"))
    samples = torch.tensor([[[[2.0, -4.0]]], [[[8.0, 1.0]]]])

    class ExternalNoise:
        seed = 739

        def generate_noise(self, latent: Any) -> torch.Tensor:
            return self.draw(latent)[0]

        def draw(self, latent: Any) -> tuple[torch.Tensor, torch.Generator]:
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            torch.randn(3, generator=generator)
            return torch.randn(latent["samples"].shape, generator=generator), generator

    class GeneratorNoise(ExternalNoise):
        generate_noise_with_generator = ExternalNoise.draw

    class NoncallableNoise(ExternalNoise):
        generate_noise_with_generator = 7

    class Sample:
        @property
        def __signature__(self) -> Any:
            if source_kind == "uninspectable":
                raise ValueError("This callable has no inspectable signature")
            raise AssertionError("Tensor-only sources must not inspect guider.sample")

        def __call__(
            self,
            noise: torch.Tensor,
            latent: torch.Tensor,
            _sampler: Any,
            _sigmas: Any,
            *,
            seed: int,
            noise_generator: torch.Generator | None = None,
            **_kwargs: Any,
        ) -> torch.Tensor:
            generator = (
                torch.Generator(device="cpu").manual_seed(seed)
                if noise_generator is None
                else noise_generator
            )
            return latent + 2 * noise + torch.randn(latent.shape, generator=generator)

    class Guider:
        model_patcher = patcher
        sample = Sample().__call__ if source_kind == "generator" else Sample()

    noise = {
        "generator": GeneratorNoise,
        "tensor": ExternalNoise,
        "noncallable": NoncallableNoise,
        "uninspectable": GeneratorNoise,
    }[source_kind]()
    # Independently advance the expected stream through the source's private
    # prefix and initial tensor; tensor-only guiders instead start at the seed.
    expected_generator = torch.Generator().manual_seed(739)
    torch.randn(3, generator=expected_generator)
    initial = torch.randn(samples.shape, generator=expected_generator)
    if source_kind != "generator":
        expected_generator.manual_seed(739)
    expected = samples + 2 * initial + torch.randn(samples.shape, generator=expected_generator)
    state = torch.get_rng_state()
    for _ in range(2):
        result = custom_sampling.SamplerCustomAdvanced.execute(
            noise=noise,
            guider=Guider(),
            sampler=object(),
            sigmas=torch.tensor([1.0, 0.0]),
            latent_image={"samples": samples},
        )["output"]
        assert torch.equal(result["samples"], expected)
        assert result["sampling_noise_seed"] == 739
        assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("uninspectable", (False, True))
def test_advanced_sampling_preserves_guiders_without_generator_support(
    uninspectable: bool,
) -> None:
    from dinkster_api.v1 import initialize_inference_process
    from dinkster_sampling.noise import RandomNoise

    initialize_inference_process()
    from dinkster_inference import samplers
    from dinkster_inference.model_patcher import ModelPatcher

    patcher = ModelPatcher(_RealModel(), torch.device("cpu"), torch.device("cpu"))
    patcher.model.current_patcher = patcher
    inner = samplers.CFGGuider(patcher)
    inner.set_conds([], [])

    class Sample:
        if uninspectable:
            __signature__ = object()

        def __call__(
            self,
            noise: Any,
            latent: Any,
            sampler: Any,
            sigmas: Any,
            *,
            denoise_mask: Any,
            callback: Any,
            disable_pbar: bool,
            seed: int,
        ) -> Any:
            return inner.sample(
                noise,
                latent,
                sampler,
                sigmas,
                denoise_mask=denoise_mask,
                callback=callback,
                disable_pbar=disable_pbar,
                seed=seed,
            )

    class Guider:
        model_patcher = patcher
        sample = Sample()

    source = {"samples": torch.tensor([[[[2.0, -4.0]]], [[[8.0, 1.0]]]])}
    noise = RandomNoise.execute(noise_seed=739)["NOISE"]
    sampler = samplers.ksampler("euler", {"s_churn": 3.0})
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    before = torch.get_rng_state()
    actual = custom_sampling.SamplerCustomAdvanced.execute(
        noise=noise,
        guider=Guider(),
        sampler=sampler,
        sigmas=sigmas,
        latent_image=source,
    )["output"]
    expected = inner.sample(
        noise.generate_noise(source),
        source["samples"],
        sampler,
        sigmas,
        seed=739,
        disable_pbar=True,
    )
    assert torch.equal(actual["samples"], expected)
    assert torch.equal(torch.get_rng_state(), before)


@pytest.mark.parametrize("seed", (0, 2**64 - 1, None, True))
def test_advanced_sampling_marks_its_results_only_with_a_seed_it_knows(seed: object) -> None:
    from dinkster_api.v1 import initialize_inference_process

    initialize_inference_process()
    from dinkster_inference import samplers
    from dinkster_inference.model_patcher import ModelPatcher

    class Noise:
        def __init__(self) -> None:
            self.seed = seed

        def generate_noise(self, latent: dict[str, Any]) -> torch.Tensor:
            return torch.zeros_like(latent["samples"])

    patcher = ModelPatcher(_RealModel(), torch.device("cpu"), torch.device("cpu"))
    patcher.model.current_patcher = patcher
    guider = samplers.CFGGuider(patcher)
    guider.set_conds([], [])
    # The source was sampled before with another seed.
    source = {"samples": torch.tensor([[[[2.0, -4.0]]], [[[8.0, 1.0]]]]), "sampling_noise_seed": 91}
    # A step, and one sigma alone, which runs no step but adds the noise of this source: a
    # source of another pack is taken to give noise.
    for sigmas in ([1.0, 0.0], [1.0]):
        results = custom_sampling.SamplerCustomAdvanced.execute(
            noise=Noise(),
            guider=guider,
            sampler=samplers.ksampler("euler"),
            sigmas=torch.tensor(sigmas),
            latent_image=source,
        )
        for name in ("output", "denoised_output"):
            if type(seed) is int:
                assert results[name]["sampling_noise_seed"] == seed
            else:
                # No seed or not a seed: unknown, and the earlier sampling's seed must not stand in.
                assert "sampling_noise_seed" not in results[name]
    assert source["sampling_noise_seed"] == 91 and set(source) == {"samples", "sampling_noise_seed"}

    # An empty schedule is no sampling: the latent stays marked, or unmarked, as it came.
    for earlier in ({"sampling_noise_seed": 91}, {}):
        results = custom_sampling.SamplerCustomAdvanced.execute(
            noise=Noise(),
            guider=guider,
            sampler=samplers.ksampler("euler"),
            sigmas=torch.tensor([]),
            latent_image={"samples": source["samples"], **earlier},
        )
        for name in ("output", "denoised_output"):
            seen = results[name]
            assert ("sampling_noise_seed" in seen) == bool(earlier)
            assert seen.get("sampling_noise_seed") == earlier.get("sampling_noise_seed")


@pytest.mark.parametrize("advanced", (False, True))
def test_one_sigma_marks_its_result_only_when_it_adds_seeded_noise(advanced: bool) -> None:
    from dinkster_api.v1 import initialize_inference_process
    from dinkster_sampling.noise import DisableNoise, RandomNoise

    initialize_inference_process()
    from dinkster_inference import samplers
    from dinkster_inference.model_patcher import ModelPatcher

    patcher = ModelPatcher(_RealModel(), torch.device("cpu"), torch.device("cpu"))
    patcher.model.current_patcher = patcher
    samples = torch.tensor([[[[2.0, -4.0]]], [[[8.0, 1.0]]]])

    def run(seed: int, sigma: float, add_noise: bool, earlier: dict[str, int]) -> Any:
        latent = {"samples": samples.clone(), **earlier}
        if not advanced:
            return custom_sampling.SamplerCustom.execute(
                model=patcher,
                add_noise=add_noise,
                noise_seed=seed,
                cfg=1.0,
                positive=[],
                negative=[],
                sampler=samplers.ksampler("euler"),
                sigmas=torch.tensor([sigma]),
                latent_image=latent,
            )
        guider = samplers.CFGGuider(patcher)
        guider.set_conds([], [])
        source = RandomNoise.execute(noise_seed=seed) if add_noise else DisableNoise.execute()
        return custom_sampling.SamplerCustomAdvanced.execute(
            noise=source["NOISE"],
            guider=guider,
            sampler=samplers.ksampler("euler"),
            sigmas=torch.tensor([sigma]),
            latent_image=latent,
        )

    for earlier in ({"sampling_noise_seed": 91}, {}):
        # One sigma runs no step, but its noise goes into the latent: the fixture's model adds
        # sigma times the noise and its latent format scales the result by 3.
        for seed in (7, 41):
            results = run(seed, 1.0, True, earlier)
            noise = torch.randn(samples.shape, generator=torch.Generator().manual_seed(seed))
            for name in ("output", "denoised_output"):
                torch.testing.assert_close(results[name]["samples"], (samples + noise) * 3)
                assert results[name]["sampling_noise_seed"] == seed
        # Without noise, or with a sigma of 0 that scales it away, no seed reaches the latent,
        # and the latent stays marked, or unmarked, as it came.
        for sigma, add_noise in ((1.0, False), (0.0, True)):
            first, second = (run(seed, sigma, add_noise, earlier) for seed in (7, 41))
            for name in ("output", "denoised_output"):
                assert torch.equal(first[name]["samples"], second[name]["samples"])
                for seen in (first[name], second[name]):
                    assert ("sampling_noise_seed" in seen) == bool(earlier)
                    assert seen.get("sampling_noise_seed") == earlier.get("sampling_noise_seed")


@pytest.mark.parametrize(
    "mode,in_process",
    (("noise", True), ("empty", True), ("empty", False), ("advanced", True), ("advanced", False)),
)
def test_custom_sampling_on_ordinary_hosts(mode: str, in_process: bool) -> None:
    from dinkster_api.v1 import materialize_latent
    from dinkster_graph import Graph, GraphNode, Link

    # The fixture's noise source is seeded with 41; the other modes take the ends of the seed range.
    seed = {"noise": 0, "empty": 2**64 - 1, "advanced": 41}[mode]

    from dinkster.compose import PackSpec, ServingComposer, _installed_pack_spec

    async def scenario() -> None:
        root = Path(__file__).resolve().parent
        specs = (
            *(
                _installed_pack_spec(identity, module, in_process=in_process)
                for identity, module in (
                    ("dinkster-latent", "dinkster_latent"),
                    ("dinkster-conditioning", "dinkster_conditioning"),
                    ("dinkster-sampling", "dinkster_sampling"),
                )
            ),
            PackSpec(root / "fixtures/custom_sampling/dinkster-pack.toml"),
        )
        manifests = tuple(Path(spec.manifest) for spec in specs)
        composer = ServingComposer(
            worker_env={
                "CUDA_VISIBLE_DEVICES": CPU_CUDA_VISIBLE_DEVICES,
                "DINKSTER_ACCELERATOR": "cpu",
                "PYTHONPATH": os.pathsep.join((str(root), str(root / "fixtures/custom_sampling"))),
            }
        )
        try:
            for spec in specs:
                await composer.add_pack(
                    PackSpec(
                        manifest=spec.manifest,
                        packs=spec.packs,
                        trust_reserved=True,
                        in_process=in_process,
                        worker_group=None if in_process else "custom-sampling-fixture",
                        group_manifests=() if in_process else manifests,
                    )
                )
            inputs: dict[str, Any] = {
                "sampler": Link("source", "sampler"),
                "sigmas": Link("source", "sigmas"),
                "latent_image": Link("source", "latent"),
            }
            if mode == "advanced":
                inputs.update(noise=Link("source", "noise"), guider=Link("source", "guider"))
            else:
                inputs.update(
                    model=Link("source", "model"),
                    positive=Link("source", "positive"),
                    negative=Link("source", "negative"),
                    cfg=2.0,
                    noise_seed=seed,
                    add_noise=mode == "noise",
                )
            graph = Graph(
                nodes={
                    "source": GraphNode("custom-sampling-fixture.source", {}),
                    "sample": GraphNode(
                        "dinkster.sampling.sampler_custom_advanced"
                        if mode == "advanced"
                        else "dinkster.sampling.sampler_custom",
                        inputs,
                    ),
                    "inspect": GraphNode(
                        "custom-sampling-fixture.consumer",
                        {
                            "output": Link("sample", "output"),
                            "denoised_output": Link("sample", "denoised_output"),
                            "source": Link("source", "latent"),
                            "add_noise": mode != "empty",
                            "seed": seed,
                        },
                    ),
                }
            )
            engine = composer.composition.make_engine(lambda _: None)
            for attempt in range(2):
                result = await engine.run(graph, ["inspect", "sample"])
                assert result.outputs["inspect"]["sampled"].resolve() is True
                assert set(result.cached) == (set(graph.nodes) if attempt else set())
                # The seed of this sampling reaches the caller exactly, fresh and from the cache.
                for name in ("output", "denoised_output"):
                    sampled = materialize_latent(result.outputs["sample"][name].resolve())
                    assert type(sampled["sampling_noise_seed"]) is int
                    assert sampled["sampling_noise_seed"] == seed
        finally:
            await composer.close()

    asyncio.run(scenario())
