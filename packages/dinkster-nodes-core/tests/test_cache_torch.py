"""Cache reuse preserves current inputs and resets on spatial changes."""

from typing import Any

import pytest
import torch
from dinkster_api.v1 import initialize_inference_process
from dinkster_core.models.cache import EasyCache, LazyCache


@pytest.fixture
def model(request: pytest.FixtureRequest) -> Any:
    initialize_inference_process()
    from dinkster_inference.model_base import BaseModel
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.supported_models_base import BASE

    config = BASE(
        {
            "image_size": 8,
            "in_channels": 4,
            "out_channels": 4,
            "model_channels": 32,
            "num_res_blocks": 1,
            "channel_mult": [1],
            "use_spatial_transformer": True,
            "context_dim": 32,
            "transformer_depth": [0],
            "transformer_depth_output": [0, 0],
            "transformer_depth_middle": 0,
        }
    )
    config.unet_config["num_head_channels"] = 32
    audio_video = getattr(request, "param", "unet") == "ltx-av"
    if audio_video:
        from dinkster_inference.latent_formats import LTXV
        from dinkster_inference.ldm.lightricks.av_model import LTXAVModel

        config = BASE(
            {
                "in_channels": 128,
                "audio_in_channels": 128,
                "cross_attention_dim": 24,
                "audio_cross_attention_dim": 24,
                "attention_head_dim": 24,
                "audio_attention_head_dim": 24,
                "num_attention_heads": 1,
                "audio_num_attention_heads": 1,
                "caption_channels": 24,
                "num_layers": 1,
                "dtype": torch.float32,
            }
        )
        config.latent_format = LTXV()
        runtime = BaseModel(config, device=torch.device("cpu"), unet_model=LTXAVModel)
    else:
        runtime = BaseModel(config, device=torch.device("cpu"))
    with torch.no_grad():
        for parameter in runtime.parameters():
            parameter.zero_()
        if audio_video:
            runtime.diffusion_model.proj_out.bias.fill_(0.125)
            runtime.diffusion_model.audio_proj_out.bias.fill_(0.75)
        else:
            runtime.diffusion_model.out[-1].bias.copy_(torch.tensor([0.125, 0.25, 0.375, 0.5]))
    patcher = ModelPatcher(runtime, torch.device("cpu"), torch.device("cpu"))
    runtime.current_patcher = patcher
    return patcher


@pytest.mark.parametrize("model", ("ltx-av",), indirect=True)
def test_easycache_keeps_conditioning_residuals_when_batch_order_changes(model: Any) -> None:
    from dinkster_inference import sampler_helpers

    patched = EasyCache.execute(
        model=model, reuse_threshold=3.0, start_percent=0.0, end_percent=1.0, verbose=False
    )["MODEL"]
    sampler_helpers.prepare_model_patcher(patched, {}, patched.model_options)
    options = patched.model_options["transformer_options"]
    options["easycache"].prepare_timesteps(model.model.model_sampling)
    with torch.inference_mode():
        for values, audio_values, uuids, size, residual, audio_residual in (
            ((1.0, 7.0), (3.0, 11.0), ["positive", "negative"], (5, 7), (0.0, 0.0), (0.0, 0.0)),
            ((2.0, 8.0), (4.0, 13.0), ["positive", "negative"], (5, 7), (0.0, 0.0), (0.0, 0.0)),
            (
                (20.0, 4.0),
                (10.0, 22.0),
                ["negative", "positive"],
                (5, 7),
                (12.0, 2.0),
                (-3.0, 18.0),
            ),
            ((30.0, 6.0), (1.0, 9.0), ["negative", "positive"], (6, 8), (0.0, 0.0), (0.0, 0.0)),
        ):
            options.update(uuids=uuids, sigmas=torch.tensor([5.0]))
            video = torch.tensor(values).reshape(2, 1, 1, 1, 1).expand(2, 128, 1, *size).clone()
            audio = torch.tensor(audio_values).reshape(2, 1, 1, 1).expand(2, 8, 4, 16).clone()
            result = model.model.diffusion_model(
                [video, audio],
                torch.tensor([0.5, 0.5]),
                torch.ones(2, 2, 48),
                transformer_options=options,
            )
            expected_video = 0.125 + torch.tensor(residual).reshape(2, 1, 1, 1, 1)
            expected_audio = 0.75 + torch.tensor(audio_residual).reshape(2, 1, 1, 1)
            torch.testing.assert_close(
                result[0], expected_video.expand(2, 128, 1, *size), rtol=0, atol=0
            )
            torch.testing.assert_close(
                result[1], expected_audio.expand(2, 8, 4, 16), rtol=0, atol=0
            )


def test_lazycache_adds_residual_to_current_input_and_resets_on_resize(model: Any) -> None:
    from dinkster_inference import sampler_helpers, samplers

    patched = LazyCache.execute(
        model=model, reuse_threshold=3.0, start_percent=0.0, end_percent=1.0, verbose=False
    )["MODEL"]
    sampler_helpers.prepare_model_patcher(patched, {}, patched.model_options)
    patched.model_options["transformer_options"]["easycache"].prepare_timesteps(
        model.model.model_sampling
    )
    guider = samplers.CFGGuider(patched)
    guider.inner_model = model.model
    guider.set_conds([[torch.zeros(1, 2, 32), {}]], [])
    guider.conds = samplers.process_conds(
        model.model, torch.ones(1, 4, 5, 7), guider.original_conds, torch.device("cpu")
    )
    bias = torch.tensor([0.125, 0.25, 0.375, 0.5]).reshape(1, 4, 1, 1)
    with torch.inference_mode():
        for value, sigma, size, expected_sigma in (
            (10.0, 5.0, (5, 7), 5.0),
            (11.0, 4.0, (5, 7), 4.0),
            (12.0, 3.0, (5, 7), 4.0),
            (12.25, 2.0, (6, 8), 2.0),
        ):
            x = torch.full((1, 4, *size), value)
            result = guider.outer_predict_noise(
                x, torch.tensor([sigma]), model_options=patched.model_options
            )
            expected = value - expected_sigma * bias
            torch.testing.assert_close(result, expected.expand(1, 4, *size), rtol=0, atol=0)
