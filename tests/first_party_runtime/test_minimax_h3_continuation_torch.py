"""MiniMax H3 continuation through the Torch sampler."""

from __future__ import annotations

from typing import Any

import torch
from dinkster_api.v1 import initialize_inference_process, materialize_latent
from dinkster_core.sampling.standard_sampling import KSampler
from dinkster_model_families.minimax import EmptyMiniMaxH3LatentAV, MiniMaxH3Continue, MiniMaxH3Join


def _small_h3() -> Any:
    initialize_inference_process()
    from dinkster_inference.model_patcher import ModelPatcher
    from dinkster_inference.supported_models import MiniMaxH3

    config = MiniMaxH3(
        {
            "image_model": "minimax_h3",
            "hidden_size": 96,
            "num_layers": 2,
            "token_refiner_num_layers": 1,
            "num_attention_heads": 3,
            "attention_head_dim": 32,
            "ffn_hidden_size": 128,
            "text_dim": 16,
            "timestep_input_dim": 32,
            "time_embed_hidden_size": 64,
            "time_embed_dim": 48,
            "rope_inv_freq_len": 4,
        }
    )
    config.set_inference_dtype(torch.float32, torch.float32)
    model = config.get_model({}, device="cpu")
    generator = torch.Generator().manual_seed(0)
    network = model.diffusion_model
    with torch.no_grad():
        for tensor in (*network.parameters(), *network.buffers()):
            tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.05)
    return ModelPatcher(model, torch.device("cpu"), torch.device("cpu"))


def test_torch_sampled_rounds_join_without_repeating_the_overlap() -> None:
    model = _small_h3()
    text = torch.Generator().manual_seed(1)
    positive = [[torch.randn(1, 5, 16, generator=text), {}]]
    negative = [[torch.randn(1, 5, 16, generator=text), {}]]

    def sample(latent: object, seed: int) -> Any:
        return KSampler.execute(
            model=model,
            seed=seed,
            steps=2,
            cfg=2.0,
            sampler_name="euler",
            scheduler="simple",
            positive=positive,
            negative=negative,
            latent_image=latent,
            denoise=1.0,
        )["LATENT"]

    def streams(latent: Any) -> tuple[torch.Tensor, torch.Tensor]:
        samples = materialize_latent(latent["samples"])
        return samples.by_role("video"), samples.by_role("audio")

    source = sample(EmptyMiniMaxH3LatentAV.execute(width=64, height=32, length=39)["LATENT"], 1)
    first = sample(MiniMaxH3Continue.execute(previous=source, length=39, overlap=22)["LATENT"], 2)
    # The second round reuses the whole carried clip, locked prefix included.
    second = sample(MiniMaxH3Continue.execute(previous=first, length=56, overlap=39)["LATENT"], 3)
    joined = MiniMaxH3Join.execute(previous=source, continuations=[first, second])["LATENT"]

    (video, audio), (v1, a1), (v2, a2) = streams(source), streams(first), streams(second)
    # The sampler holds the locked frames and ticks and replaces the rest.
    torch.testing.assert_close(v1[:, :, :7], video[:, :, -7:], rtol=0, atol=1e-5)
    torch.testing.assert_close(a1[..., :37], audio[..., -37:], rtol=0, atol=1e-5)
    assert v1[:, :, 7:].abs().max() > 0.1 and a1[..., 37:].abs().max() > 0.1
    joined_video, joined_audio = streams(joined)
    assert torch.equal(joined_video, torch.cat((video, v1[:, :, 7:], v2[:, :, 12:]), dim=2))
    assert torch.equal(joined_audio, torch.cat((audio, a1[..., 37:], a2[..., 65:]), dim=3))
    # 39 + 17 + 17 frames at 24 fps and 40 ticks per second.
    assert joined["stream_metadata"]["video"]["picture_frames"] == 73
    assert tuple(joined_audio.shape) == (1, 32, 2, 122)
