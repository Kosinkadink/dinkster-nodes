"""CPU behavior for native standard sampler nodes."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from dinkster_api.v1 import MultiStreamLatent, initialize_inference_process
from dinkster_core.sampling import custom_sampling
from dinkster_core.sampling.noise import DisableNoise
from dinkster_core.sampling.standard_sampling import KSampler, KSamplerAdvanced, PrepareSampling
from dinkster_schema import use_reporter

# Expected values below are hand-derived from the fixture model x -> x / 4,
# Euler's one-step update, and the explicitly supplied noise and masks.


class _LatentFormat:
    latent_channels = 1
    spacial_downscale_ratio = 8
    temporal_downscale_ratio = 1
    latent_dimensions = 2

    def fix_empty_latent(self, samples: torch.Tensor) -> torch.Tensor:
        return samples


class _SamplingSpace:
    sigma_max = 1.0
    sigma_min = 0.0

    def timestep(self, sigma: float) -> float:
        return sigma

    def sigma(self, timestep: float) -> float:
        return timestep

    def noise_scaling(
        self, sigma: torch.Tensor, noise: torch.Tensor, latent: torch.Tensor, _maximum: bool = False
    ) -> torch.Tensor:
        return latent + sigma.reshape((-1,) + (1,) * (noise.ndim - 1)) * noise

    def inverse_noise_scaling(self, _sigma: torch.Tensor, samples: torch.Tensor) -> torch.Tensor:
        return samples


class _CurrentPatcher:
    def prepare_state(self, *_args: object) -> None:
        pass

    def prepare_hook_patches_current_keyframe(self, *_args: object) -> None:
        pass

    def get_free_memory(self, *_args: object) -> float:
        return 1e30

    def apply_hooks(self, *_args: object, **_kwargs: object) -> dict[str, object]:
        return {}


class _TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.current_patcher = _CurrentPatcher()
        self.latent_format = _LatentFormat()
        self.model_sampling = _SamplingSpace()
        self.inputs: list[torch.Tensor] = []

    def get_dtype(self) -> torch.dtype:
        return torch.float32

    def get_writable_model(self, *_args: object) -> None:
        return None

    def memory_required(self, *_args: object, **_kwargs: object) -> int:
        return 0

    def process_latent_in(self, samples: torch.Tensor) -> torch.Tensor:
        return samples

    def process_latent_out(self, samples: torch.Tensor) -> torch.Tensor:
        return samples

    def extra_conds(self, **_kwargs: object) -> dict[str, object]:
        return {}

    def extra_conds_shapes(self, **_kwargs: object) -> dict[str, tuple[int, ...]]:
        return {}

    def scale_latent_inpaint(
        self, *, latent_image: torch.Tensor, **_kwargs: object
    ) -> torch.Tensor:
        return latent_image

    def apply_model(
        self, samples: torch.Tensor, _sigma: torch.Tensor, **_kwargs: object
    ) -> torch.Tensor:
        self.inputs.append(samples.clone())
        return samples * 0.25


def _model() -> tuple[Any, _TinyModel]:
    initialize_inference_process()
    from dinkster_inference.model_patcher import ModelPatcher

    raw = _TinyModel()
    return ModelPatcher(raw, torch.device("cpu"), torch.device("cpu")), raw


def _conditioning() -> list[list[object]]:
    return [[None, {}]]


def _latent() -> dict[str, object]:
    return {
        "samples": torch.tensor([[[[0.25, -0.5, 1.0], [2.0, -3.0, 0.75]]]], dtype=torch.float32),
        "batch_index": (2, 0),
        "noise_mask": torch.tensor([[[[1.0, 0.0, 0.5], [0.25, 0.75, 1.0]]]]),
        "downscale_ratio_spacial": 8,
        "downscale_ratio_temporal": 1,
        "preserved": "metadata",
    }


def _batch_noise(samples: torch.Tensor, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    draws = [torch.randn((1, *samples.shape[1:]), generator=generator) for _ in range(3)]
    return torch.cat((draws[2], draws[0]))


@pytest.mark.parametrize("kind", ("standard", "advanced", "custom", "custom_advanced"))
@pytest.mark.parametrize("indices", (None, (0, 1), (3, 5)))
def test_sampling_nodes_continue_initial_noise_stream_through_churn(
    kind: str, indices: tuple[int, ...] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, _ = _model()
    from dinkster_core.sampling.noise import RandomNoise
    from dinkster_inference import samplers

    source = torch.arange(12, dtype=torch.float32).reshape(2, 1, 2, 3) / 7 - 0.8
    latent: dict[str, Any] = {"samples": source}
    if indices is not None:
        latent["batch_index"] = indices
    factory = samplers.sampler_object

    # KSampler has no churn widget. Configure its real Euler sampler at the factory
    # boundary; all node noise preparation and sampling still run normally.
    monkeypatch.setattr(
        samplers, "sampler_object", lambda name: samplers.ksampler(name, {"s_churn": 3.0})
    )
    options = dict(
        model=model,
        cfg=1.0,
        positive=_conditioning(),
        negative=_conditioning(),
        latent_image=latent,
    )
    before = torch.get_rng_state()
    if kind == "standard":
        actual = KSampler.execute(
            **options, seed=918, steps=2, sampler_name="euler", scheduler="normal", denoise=1.0
        )["LATENT"]
    elif kind == "advanced":
        actual = KSamplerAdvanced.execute(
            **options,
            noise_seed=918,
            add_noise="enable",
            steps=2,
            sampler_name="euler",
            scheduler="normal",
            start_at_step=0,
            end_at_step=2,
            return_with_leftover_noise=False,
        )["LATENT"]
    else:
        sampler = samplers.ksampler("euler", {"s_churn": 3.0})
        sigmas = torch.tensor([1.0, 0.5, 0.0])
        if kind == "custom":
            actual = custom_sampling.SamplerCustom.execute(
                **options, add_noise=True, noise_seed=918, sampler=sampler, sigmas=sigmas
            )["output"]
        else:
            guider = samplers.CFGGuider(model)
            guider.set_conds(_conditioning(), _conditioning())
            guider.set_cfg(1.0)
            actual = custom_sampling.SamplerCustomAdvanced.execute(
                noise=RandomNoise.execute(noise_seed=918)["NOISE"],
                guider=guider,
                sampler=sampler,
                sigmas=sigmas,
                latent_image=latent,
            )["output"]
    assert torch.equal(torch.get_rng_state(), before)
    monkeypatch.setattr(samplers, "sampler_object", factory)

    stream = torch.Generator().manual_seed(918)
    if indices is None:
        noise = torch.randn(source.shape, generator=stream)
    else:
        draws = [torch.randn((1, 1, 2, 3), generator=stream) for _ in range(max(indices) + 1)]
        noise = torch.cat([draws[index] for index in indices])
    expected = source + noise
    gamma = 2**0.5 - 1
    for sigma, following in ((1.0, 0.5), (0.5, 0.0)):
        raised = sigma * (1 + gamma)
        expected += torch.randn(expected.shape, generator=stream) * (raised**2 - sigma**2) ** 0.5
        derivative = (expected - expected * 0.25) / raised
        expected += derivative * (following - raised)
    torch.testing.assert_close(actual["samples"], expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("denoise,seed", ((1.0, 0), (0.5, 2**64 - 1), (0.0, 739)))
def test_ksampler_runs_pinned_cpu_engine_with_seed_batch_mask_and_source_preservation(
    denoise: float, seed: int
) -> None:
    model, raw = _model()
    source = _latent()
    # A seed the source carries belongs to an earlier sampling.
    source["sampling_noise_seed"] = 91
    original = source["samples"].clone()
    mask = source["noise_mask"]

    result = KSampler.execute(
        model=model,
        seed=seed,
        steps=1,
        cfg=1.0,
        sampler_name="euler",
        scheduler="normal",
        positive=_conditioning(),
        negative=_conditioning(),
        latent_image=source,
        denoise=denoise,
    )["LATENT"]

    # Sampling that runs no step is no sampling: the earlier one's seed stays.
    marked = 91 if denoise == 0 else seed
    assert type(result["sampling_noise_seed"]) is int and result["sampling_noise_seed"] == marked
    assert source["sampling_noise_seed"] == 91
    if denoise == 0:
        assert raw.inputs == []
        torch.testing.assert_close(result["samples"], original)
        return
    expected_source = original.repeat(2, 1, 1, 1)
    noise = _batch_noise(expected_source, seed)
    expected_input = (expected_source + noise * denoise) * mask + expected_source * (1.0 - mask)
    expected = expected_input * 0.25 * mask + expected_source * (1.0 - mask)
    assert len(raw.inputs) == 1
    torch.testing.assert_close(raw.inputs[0], expected_input)
    torch.testing.assert_close(result["samples"], expected)
    assert torch.equal(source["samples"], original)


@pytest.mark.parametrize("negative", (None, [[None, {}]]))
def test_ksampler_runs_every_interval_of_a_schedule_longer_than_steps(
    negative: list[list[object]] | None,
) -> None:
    model, raw = _model()
    # ddim_uniform reads every second entry of this table for 4 steps:
    # sigmas 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, which is five intervals.
    raw.model_sampling.sigmas = torch.linspace(0.1, 1.0, 10)
    samples = torch.tensor([[[[0.25, -0.5, 1.0], [2.0, -3.0, 0.75]]]])

    result = KSampler.execute(
        model=model,
        seed=739,
        steps=4,
        cfg=1.0,
        sampler_name="euler",
        scheduler="ddim_uniform",
        positive=_conditioning(),
        negative=negative,
        latent_image={"samples": samples},
        denoise=1.0,
    )["LATENT"]

    noise = torch.randn(samples.shape, generator=torch.Generator(device="cpu").manual_seed(739))
    # Euler on x -> x / 4 scales x by 1 - 0.75 * (1 - next / sigma) per interval:
    # 0.85 * 0.8125 * 0.75 * 0.625 * 0.25.
    assert len(raw.inputs) == 5
    torch.testing.assert_close(result["samples"], (samples + noise) * 0.0809326171875)


@pytest.mark.parametrize("sampler_name", ("euler", "lcm", "lcm_upscale"))
@pytest.mark.parametrize("source_kind", ("random", "tensor_only", "disabled"))
def test_dual_model_sampling_preserves_per_call_noise_stream(
    sampler_name: str, source_kind: str
) -> None:
    initialize_inference_process()
    from dinkster_core.sampling.advanced_samplers import SamplerLCMUpscale
    from dinkster_core.sampling.cfg_guiders import DualModelGuider
    from dinkster_core.sampling.noise import RandomNoise
    from dinkster_inference import samplers
    from dinkster_inference.model_patcher import ModelPatcher

    class NegativeModel(_TinyModel):
        def apply_model(self, *args: Any, **kwargs: Any) -> torch.Tensor:
            return super().apply_model(*args, **kwargs) * 2

    model, positive = _model()
    negative = NegativeModel()
    negative_model = ModelPatcher(negative, torch.device("cpu"), torch.device("cpu"))
    source = torch.arange(12, dtype=torch.float32).reshape(2, 1, 2, 3) / 7 - 0.8
    latent = {"samples": source, "batch_index": (3, 5)}
    random = RandomNoise.execute(noise_seed=739)["NOISE"]

    class TensorOnly:
        seed = 739

        def generate_noise(self, latent: object) -> Any:
            return random.generate_noise(latent)

    noise = (
        random
        if source_kind == "random"
        else TensorOnly()
        if source_kind == "tensor_only"
        else DisableNoise.execute()["NOISE"]
    )
    seed = noise.seed
    stream = torch.Generator().manual_seed(seed)
    if source_kind == "disabled":
        initial = torch.zeros_like(source)
    else:
        draws = [torch.randn((1, 1, 2, 3), generator=stream) for _ in range(6)]
        initial = torch.cat((draws[3], draws[5]))
    # LCM has its own explicit noise sampler; churn and LCM Upscale use the
    # initial-noise continuation, or the offset-two fallback for tensor-only sources.
    if sampler_name == "lcm":
        stream = torch.Generator().manual_seed(seed + 1)
    elif source_kind != "random":
        stream = torch.Generator().manual_seed(seed + 2)
    expected = source + initial
    for sigma, following in ((1.0, 0.5), (0.5, 0.0)):
        if sampler_name == "euler":
            raised = sigma * 2**0.5
            expected += (
                torch.randn(expected.shape, generator=stream) * (raised**2 - sigma**2) ** 0.5
            )
            expected += (expected - expected * -0.25) / raised * (following - raised)
        else:
            expected *= -0.25
            if following:
                expected += following * torch.randn(expected.shape, generator=stream)
    sampler = (
        SamplerLCMUpscale.execute(scale_ratio=1.0, scale_steps=-1, upscale_method="bilinear")[
            "SAMPLER"
        ]
        if sampler_name == "lcm_upscale"
        else samplers.ksampler(sampler_name, {"s_churn": 3.0} if sampler_name == "euler" else {})
    )
    guider = DualModelGuider.execute(
        model=model,
        model_negative=negative_model,
        positive=_conditioning(),
        negative=_conditioning(),
        cfg=3.0,
    )["GUIDER"]
    before = torch.get_rng_state()
    for _ in range(2):
        actual = custom_sampling.SamplerCustomAdvanced.execute(
            noise=noise,
            guider=guider,
            sampler=sampler,
            sigmas=torch.tensor([1.0, 0.5, 0.0]),
            latent_image=latent,
        )["output"]["samples"]
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert positive.inputs and negative.inputs
    assert torch.equal(torch.get_rng_state(), before)


def test_saved_ab3_request_runs_midpoint_then_multistep() -> None:
    def run(sampler: str) -> torch.Tensor:
        model, raw = _model()
        result = KSampler.execute(
            model=model,
            seed=739,
            steps=4,
            cfg=1.0,
            sampler_name=sampler,
            scheduler="normal",
            positive=_conditioning(),
            negative=_conditioning(),
            latent_image=_latent(),
            denoise=1.0,
        )["LATENT"]
        # AB3 evaluates an extra midpoint on its first interval.
        assert len(raw.inputs) == (5 if sampler == "ab3" else 4)
        assert result["sampling_noise_seed"] == 739
        return result["samples"]

    actual = run("ab3")
    assert not torch.allclose(actual, run("euler"))
    assert torch.equal(actual, run("ab3"))


def test_saved_ab3_request_cannot_fall_back_to_euler(monkeypatch: pytest.MonkeyPatch) -> None:
    model, raw = _model()
    from dinkster_inference import samplers

    monkeypatch.setattr(samplers, "SAMPLER_NAMES", ["euler"])
    with pytest.raises(ValueError, match="ab3"):
        KSampler.execute(
            model=model,
            seed=739,
            steps=4,
            cfg=1.0,
            sampler_name="ab3",
            scheduler="normal",
            positive=_conditioning(),
            negative=_conditioning(),
            latent_image=_latent(),
            denoise=1.0,
        )
    assert not raw.inputs


@pytest.mark.parametrize("sampler", ("dpm_2", "dpm_2_ancestral", "uni_pc", "uni_pc_bh2"))
def test_sampler_schedule_uses_extra_interval_before_advanced_cutoffs(sampler: str) -> None:
    model, _ = _model()

    def schedule(start: int, leftover: bool, denoise: float = 1.0) -> Any:
        return PrepareSampling.execute(
            model=model,
            noise_seed=739,
            steps=4,
            sampler_name=sampler,
            scheduler="normal",
            denoise=denoise,
            add_noise="disable",
            start_at_step=start,
            end_at_step=3,
            return_with_leftover_noise=leftover,
        )["sigmas"]

    # The fixture's linear schedule spans five intervals instead of four.
    torch.testing.assert_close(schedule(1, True), torch.tensor([0.8, 0.6, 0.4]))
    torch.testing.assert_close(schedule(1, False), torch.tensor([0.8, 0.6, 0.0]))
    torch.testing.assert_close(schedule(1, True, 0.5), torch.tensor([4, 3, 2]) / 9)
    assert schedule(3, True).numel() == 0


@pytest.mark.parametrize("leftover,scale", ((True, 0.375), (False, 0.75)))
def test_advanced_partial_interval_distinguishes_leftover_from_full_denoise(
    leftover: bool, scale: float
) -> None:
    model, raw = _model()
    source = _latent()
    original = source["samples"].clone()
    result = KSamplerAdvanced.execute(
        model=model,
        add_noise="disable",
        noise_seed=918,
        steps=2,
        cfg=1.0,
        sampler_name="euler",
        scheduler="normal",
        positive=_conditioning(),
        negative=_conditioning(),
        latent_image=source,
        start_at_step=0,
        end_at_step=1,
        return_with_leftover_noise=leftover,
    )["LATENT"]
    assert len(raw.inputs) == 1
    torch.testing.assert_close(result["samples"], original * (1 - scale * source["noise_mask"]))
    assert torch.equal(source["samples"], original)
    assert result["preserved"] == "metadata"
    assert result["downscale_ratio_spacial"] == 8
    assert result["downscale_ratio_temporal"] == 1


def test_ksampler_advanced_uses_noise_and_step_boundaries() -> None:
    model, raw = _model()
    source = _latent()
    source["sampling_noise_seed"] = 91
    original = source["samples"].clone()

    result = KSamplerAdvanced.execute(
        model=model,
        add_noise="disable",
        noise_seed=918,
        steps=2,
        cfg=1.0,
        sampler_name="euler",
        scheduler="normal",
        positive=_conditioning(),
        negative=_conditioning(),
        latent_image=source,
        start_at_step=1,
        end_at_step=2,
        return_with_leftover_noise=True,
    )["LATENT"]

    assert len(raw.inputs) == 1
    torch.testing.assert_close(raw.inputs[0], original)
    torch.testing.assert_close(
        result["samples"],
        original * 0.25 * source["noise_mask"] + original * (1.0 - source["noise_mask"]),
    )
    assert torch.equal(source["samples"], original)
    # Without initial noise the seed still drives the sampler, so it is the seed of this sampling.
    assert result["sampling_noise_seed"] == 918
    assert source["sampling_noise_seed"] == 91


def test_ksampler_advanced_past_its_schedule_leaves_an_unmarked_latent_unmarked() -> None:
    model, raw = _model()
    source = _latent()

    result = KSamplerAdvanced.execute(
        model=model,
        add_noise="enable",
        noise_seed=918,
        steps=2,
        cfg=1.0,
        sampler_name="euler",
        scheduler="normal",
        positive=_conditioning(),
        negative=_conditioning(),
        latent_image=source,
        start_at_step=2,
        end_at_step=2,
        return_with_leftover_noise=False,
    )["LATENT"]

    assert raw.inputs == []
    torch.testing.assert_close(result["samples"], source["samples"])
    assert "sampling_noise_seed" not in result


def test_native_sampling_result_carries_its_seed() -> None:
    class Native:
        def sample_native(self, *, latent: dict[str, object], **_: object) -> dict[str, object]:
            return {**latent, "samples": "sampled"}

    source: dict[str, object] = {"samples": "empty"}
    result = KSampler.execute(
        model=Native(),
        seed=2**64 - 1,
        steps=4,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        positive=_conditioning(),
        negative=_conditioning(),
        latent_image=source,
        denoise=1.0,
    )["LATENT"]

    assert result == {"samples": "sampled", "sampling_noise_seed": 2**64 - 1}
    assert source == {"samples": "empty"}


@pytest.mark.parametrize("advanced", (False, True))
def test_av_streams_execute_real_pinned_cpu_sampler_and_callback(advanced: bool) -> None:
    from dinkster_inference import samplers

    model, raw = _model()
    video = torch.tensor([[[[[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]]]]])
    audio = torch.tensor([[[2.0, -1.0, 3.0, -4.0]]])
    samples = MultiStreamLatent.from_pairs((("video", video), ("audio", audio)))
    masks = MultiStreamLatent.from_pairs(
        (("video", torch.ones_like(video)), ("audio", torch.zeros_like(audio)))
    )
    source = {"samples": samples, "noise_mask": masks, "note": "preserved"}
    if advanced:
        guider = samplers.CFGGuider(model)
        guider.set_conds(_conditioning(), _conditioning())
        guider.set_cfg(1.0)

        class NativeNoise:
            seed = 19

            def generate_noise(self, latent: dict[str, object]) -> object:
                assert type(latent["samples"]) is MultiStreamLatent
                assert latent["samples"].roles == ("video", "audio")
                return DisableNoise.execute()["NOISE"].generate_noise(latent)

        progress: list[tuple[object, object]] = []
        with use_reporter(
            lambda name, data, _: (
                progress.append((data["step"], data["total"])) if name == "progress" else None
            )
        ):
            result = custom_sampling.SamplerCustomAdvanced.execute(
                noise=NativeNoise(),
                guider=guider,
                sampler=samplers.ksampler("euler"),
                sigmas=torch.tensor([1.0, 0.0]),
                latent_image=source,
            )
        assert progress == [(1, 1)]
        outputs = (result["output"], result["denoised_output"])
    else:
        outputs = (
            KSamplerAdvanced.execute(
                model=model,
                add_noise="disable",
                noise_seed=19,
                steps=1,
                cfg=1.0,
                sampler_name="euler",
                scheduler="normal",
                positive=_conditioning(),
                negative=_conditioning(),
                latent_image=source,
                start_at_step=0,
                end_at_step=1,
                return_with_leftover_noise=False,
            )["LATENT"],
        )
    assert len(raw.inputs) == 1
    # Hand-derived: sigma 1 -> 0 with zero noise yields x / 4 on the video
    # mask and leaves the fully masked audio unchanged, including the callback.
    for output in outputs:
        assert output["note"] == "preserved"
        assert output["samples"].roles == ("video", "audio")
        torch.testing.assert_close(output["samples"].by_role("video"), video / 4)
        torch.testing.assert_close(output["samples"].by_role("audio"), audio)
    assert source["samples"] is samples
    torch.testing.assert_close(video, torch.tensor([[[[[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]]]]]))
    torch.testing.assert_close(audio, torch.tensor([[[2.0, -1.0, 3.0, -4.0]]]))
