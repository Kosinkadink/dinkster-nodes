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


@pytest.mark.parametrize(
    "mode,in_process", (("noise", True), ("empty", True), ("advanced", True), ("advanced", False))
)
def test_custom_sampling_on_ordinary_hosts(mode: str, in_process: bool) -> None:
    from dinkster_graph import Graph, GraphNode, Link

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
                    noise_seed=41,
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
                        },
                    ),
                }
            )
            engine = composer.composition.make_engine(lambda _: None)
            for attempt in range(2):
                result = await engine.run(graph, ["inspect"])
                assert result.outputs["inspect"]["sampled"].resolve() is True
                assert set(result.cached) == (set(graph.nodes) if attempt else set())
        finally:
            await composer.close()

    asyncio.run(scenario())
