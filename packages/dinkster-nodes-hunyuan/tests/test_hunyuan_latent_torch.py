"""CPU Hunyuan image latent behavior and ordinary manifest hosting."""

from __future__ import annotations

import torch
from dinkster_api.v1 import initialize_inference_process
from dinkster_hunyuan.hunyuan_latent import EmptyHunyuanImageLatent, HunyuanRefinerLatent
from dinkster_hunyuan.hunyuan_video_image import HunyuanImageToVideo, HunyuanVideo15ImageToVideo
from dinkster_hunyuan.latent_upscale import HunyuanVideo15LatentUpscaleWithModel
from dinkster_latent.image_dimensions import GetLatentSize


def test_hunyuan_model_upscale_keeps_video_time_and_clip_identity() -> None:
    initialize_inference_process()
    from dinkster_inference.ldm.hunyuan_video.upsampler import HunyuanVideo15SRModel

    model = HunyuanVideo15SRModel(
        "720p", {"in_channels": 32, "out_channels": 32, "hidden_channels": 8, "num_blocks": 1}
    )
    with torch.no_grad():
        for parameter in model.model.parameters():
            parameter.fill_(0.01)
    source = HunyuanVideo15ImageToVideo.execute(
        positive=[], negative=[], vae=None, width=96, height=64, length=9, batch_size=2
    )["latent"]
    source["batch_index"] = [7, 2]
    result = HunyuanVideo15LatentUpscaleWithModel.execute(
        model=model,
        samples=source,
        upscale_method="bilinear",
        width=128,
        height=80,
        crop="disabled",
    )["LATENT"]
    info = GetLatentSize.execute(latent=result)
    assert (info["picture_frames"], info["frames"], info["batch_size"]) == (9, 3, 2)
    assert (info["pixel_width"], info["pixel_height"]) == (128, 80)
    assert result["batch_index"] == [7, 2]
    assert GetLatentSize.execute(latent=source)["pixel_width"] == 96


def test_hunyuan_video_latents_report_representable_frames_without_a_vae() -> None:
    for node, inputs in (
        (HunyuanImageToVideo, {"positive": [], "guidance_type": "v1 (concat)"}),
        (HunyuanVideo15ImageToVideo, {"positive": [], "negative": []}),
    ):
        for requested, represented in ((1, 1), (5, 5), (6, 5), (9, 9)):
            latent = node.execute(
                vae=None, width=96, height=64, length=requested, batch_size=1, **inputs
            )["latent"]
            info = GetLatentSize.execute(latent=latent)
            assert info["pixel_width"] == 96 and info["pixel_height"] == 64
            assert info["picture_frames"] == represented
            assert latent["description"] == {
                "kind": "video",
                "temporal": {"axis": 2, "first": 1, "stride": 4},
            }


def test_hunyuan_image_latents_preserve_source_values_and_allocate_on_cpu() -> None:
    empty = EmptyHunyuanImageLatent.execute(width=195, height=99, batch_size=2)["LATENT"]
    empty_samples = empty["samples"]
    assert tuple(empty_samples.shape) == (2, 64, 3, 6)
    assert empty_samples.dtype == torch.float32
    assert empty_samples.device.type == "cpu"
    assert not empty_samples.count_nonzero()

    samples = torch.arange(2 * 16 * 3 * 5 * 7, dtype=torch.float32).reshape(2, 16, 3, 5, 7)
    source = {"samples": samples, "batch_index": [3, 1], "unrelated": "retained"}
    positive = [[torch.ones((1, 2, 4)), {"positive": True}]]
    negative = [[torch.full((1, 2, 4), 2.0), {"negative": True}]]
    result = HunyuanRefinerLatent.execute(
        positive=positive, negative=negative, latent=source, noise_augmentation=0.35
    )
    refined = result["latent"]
    refined_samples = refined["samples"]
    assert tuple(refined_samples.shape) == (2, 32, 3, 5, 7)
    assert refined_samples.dtype == torch.float32
    assert refined_samples.device.type == "cpu"
    assert not refined_samples.count_nonzero()
    assert set(refined) == {"samples", "description", "downscale_ratio_spacial"}
    assert refined["description"] == {"kind": "picture"}
    assert refined["downscale_ratio_spacial"] == 16
    assert source["samples"] is samples
    assert source["batch_index"] == [3, 1]
    assert source["unrelated"] == "retained"
    assert positive[0][1] == {"positive": True}
    assert negative[0][1] == {"negative": True}
    for conditioning, metadata_key in (
        (result["positive"], "positive"),
        (result["negative"], "negative"),
    ):
        assert conditioning[0][0] is (positive if metadata_key == "positive" else negative)[0][0]
        assert conditioning[0][1][metadata_key] is True
        assert conditioning[0][1]["concat_latent_image"] is samples
        assert conditioning[0][1]["noise_augmentation"] == 0.35
