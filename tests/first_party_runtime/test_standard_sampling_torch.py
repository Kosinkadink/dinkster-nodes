"""CPU behavior for native standard sampler nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest
import torch
from dinkster_api.v1 import MultiStreamLatent, initialize_inference_process
from dinkster_sampling import custom_sampling
from dinkster_sampling.advanced_samplers import SamplerLCMUpscale
from dinkster_sampling.noise import DisableNoise, RandomNoise
from dinkster_sampling.standard_sampling import KSampler, KSamplerAdvanced, PrepareSampling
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
        self, sigma: torch.Tensor, noise: torch.Tensor, latent: torch.Tensor, _maximum: bool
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


@pytest.mark.parametrize("denoise", (1.0, 0.5, 0.0))
def test_ksampler_runs_pinned_cpu_engine_with_seed_batch_mask_and_source_preservation(
    denoise: float,
) -> None:
    model, raw = _model()
    source = _latent()
    original = source["samples"].clone()
    mask = source["noise_mask"]

    result = KSampler.execute(
        model=model,
        seed=739,
        steps=1,
        cfg=1.0,
        sampler_name="euler",
        scheduler="normal",
        positive=_conditioning(),
        negative=_conditioning(),
        latent_image=source,
        denoise=denoise,
    )["LATENT"]

    if denoise == 0:
        assert raw.inputs == []
        torch.testing.assert_close(result["samples"], original)
        return
    expected_source = original.repeat(2, 1, 1, 1)
    noise = _batch_noise(expected_source, 739)
    expected_input = (expected_source + noise * denoise) * mask + expected_source * (1.0 - mask)
    expected = expected_input * 0.25 * mask + expected_source * (1.0 - mask)
    assert len(raw.inputs) == 1
    torch.testing.assert_close(raw.inputs[0], expected_input)
    torch.testing.assert_close(result["samples"], expected)
    assert torch.equal(source["samples"], original)


@pytest.mark.parametrize(
    "node",
    (
        "custom",
        "advanced",
        "advanced with a guider of old",
        "advanced with a source of noise alone",
    ),
)
@pytest.mark.parametrize("batch_index", (None, (2, 0)))
def test_noise_added_between_steps_continues_the_stream_of_the_initial_noise(
    batch_index: tuple[int, ...] | None, node: str
) -> None:
    # The node draws the initial noise and LCM Upscale adds noise after its first step.
    # Both are draws of one stream of the seed, as when the seed set the stream every
    # draw came from. With a batch index the initial noise is three draws of one latent,
    # of which two are kept, and the added noise is the draw after them.
    model, raw = _model()
    from dinkster_inference import samplers

    class OldGuider(samplers.CFGGuider):
        """A guider whose sample was written before the stream argument existed."""

        def sample(  # type: ignore[override]
            self,
            noise: Any,
            latent_image: Any,
            sampler: Any,
            sigmas: Any,
            denoise_mask: Any = None,
            callback: Any = None,
            disable_pbar: bool = False,
            seed: Any = None,
        ) -> Any:
            return super().sample(
                noise, latent_image, sampler, sigmas, denoise_mask, callback, disable_pbar, seed
            )

    @dataclass(frozen=True)
    class NoiseAlone:
        """A noise source of another pack: it gives noise and offers no generator."""

        seed: int

        def generate_noise(self, latent: object) -> Any:
            return RandomNoise.execute(noise_seed=self.seed)["NOISE"].generate_noise(latent)

    samples = torch.zeros((2, 1, 2, 3))
    stream = torch.Generator().manual_seed(739)
    if batch_index is None:
        noise = torch.randn(samples.shape, generator=stream)
    else:
        draws = [torch.randn((1, *samples.shape[1:]), generator=stream) for _ in range(3)]
        noise = torch.cat((draws[2], draws[0]))
    added = torch.randn(samples.shape, generator=stream)
    if node in ("advanced with a guider of old", "advanced with a source of noise alone"):
        # No stream passes from that source or to that guider, and the added noise is the
        # seed's fallback.
        added = torch.randn(samples.shape, generator=torch.Generator().manual_seed(739 + 2))
    latent: dict[str, object] = {"samples": samples}
    if batch_index is not None:
        latent["batch_index"] = batch_index
    sampler = SamplerLCMUpscale.execute(scale_ratio=1.0, scale_steps=-1, upscale_method="bilinear")[
        "SAMPLER"
    ]
    sigmas = torch.tensor([1.0, 0.5, 0.0])

    torch.manual_seed(5)
    before = torch.get_rng_state()
    if node == "custom":
        custom_sampling.SamplerCustom.execute(
            model=model,
            add_noise=True,
            noise_seed=739,
            cfg=1.0,
            positive=_conditioning(),
            negative=_conditioning(),
            sampler=sampler,
            sigmas=sigmas,
            latent_image=latent,
        )
    else:
        guider = (OldGuider if node == "advanced with a guider of old" else samplers.CFGGuider)(
            model
        )
        guider.set_conds(_conditioning(), _conditioning())
        # One noise source feeds two samplings, and each starts the stream of the seed anew.
        source = (
            NoiseAlone(739)
            if node == "advanced with a source of noise alone"
            else RandomNoise.execute(noise_seed=739)["NOISE"]
        )
        for _ in range(2):
            custom_sampling.SamplerCustomAdvanced.execute(
                noise=source, guider=guider, sampler=sampler, sigmas=sigmas, latent_image=latent
            )

    assert torch.equal(torch.get_rng_state(), before)
    assert len(raw.inputs) == (2 if node == "custom" else 4)
    for first, second in zip(raw.inputs[::2], raw.inputs[1::2], strict=True):
        torch.testing.assert_close(first, noise)
        # The fixture model denoises x to x / 4; the sampler then adds sigma 0.5 of new noise.
        torch.testing.assert_close(second, first * 0.25 + 0.5 * added)


def test_saved_ab3_request_cannot_fall_back_to_euler(monkeypatch: pytest.MonkeyPatch) -> None:
    model, raw = _model()
    from dinkster_inference import samplers

    monkeypatch.setattr(samplers.KSampler, "SAMPLERS", ["euler"])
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

    def schedule(start: int, leftover: bool) -> Any:
        return PrepareSampling.execute(
            model=model,
            noise_seed=739,
            steps=4,
            sampler_name=sampler,
            scheduler="normal",
            denoise=1.0,
            add_noise="disable",
            start_at_step=start,
            end_at_step=3,
            return_with_leftover_noise=leftover,
        )["sigmas"]

    # The fixture's linear schedule spans five intervals instead of four.
    torch.testing.assert_close(schedule(1, True), torch.tensor([0.8, 0.6, 0.4]))
    torch.testing.assert_close(schedule(1, False), torch.tensor([0.8, 0.6, 0.0]))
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
