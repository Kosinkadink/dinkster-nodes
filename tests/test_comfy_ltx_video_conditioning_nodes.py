"""Torch-free schemas for native LTXV video conditioning nodes."""

from typing import Any, cast

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    schema_from_wire,
    schema_to_wire,
)
from dinkster_ltx import NODES
from dinkster_ltx.ltx_video_conditioning import (
    LTXVConditioning,
    LTXVCropGuides,
    LTXVImgToVideo,
    LTXVImgToVideoInplace,
)


def test_ltx_video_conditioning_schemas() -> None:
    nodes = (LTXVImgToVideo, LTXVImgToVideoInplace, LTXVConditioning, LTXVCropGuides)
    expected = (
        (
            "dinkster.ltx.ltxv_img_to_video",
            (
                ("positive", CONDITIONING_TYPE),
                ("negative", CONDITIONING_TYPE),
                ("vae", VAE_TYPE),
                ("image", IMAGE_TYPE),
                ("width", CORE_INT),
                ("height", CORE_INT),
                ("length", CORE_INT),
                ("batch_size", CORE_INT),
                ("strength", CORE_FLOAT),
            ),
            (
                ("positive", CONDITIONING_TYPE),
                ("negative", CONDITIONING_TYPE),
                ("latent", LATENT_TYPE),
            ),
        ),
        (
            "dinkster.ltx.ltxv_img_to_video_inplace",
            (
                ("vae", VAE_TYPE),
                ("image", IMAGE_TYPE),
                ("latent", LATENT_TYPE),
                ("strength", CORE_FLOAT),
                ("bypass", CORE_BOOLEAN),
            ),
            (("latent", LATENT_TYPE),),
        ),
        (
            "dinkster.ltx.ltxv_conditioning",
            (
                ("positive", CONDITIONING_TYPE),
                ("negative", CONDITIONING_TYPE),
                ("frame_rate", CORE_FLOAT),
            ),
            (("positive", CONDITIONING_TYPE), ("negative", CONDITIONING_TYPE)),
        ),
        (
            "dinkster.ltx.ltxv_crop_guides",
            (
                ("positive", CONDITIONING_TYPE),
                ("negative", CONDITIONING_TYPE),
                ("latent", LATENT_TYPE),
            ),
            (
                ("positive", CONDITIONING_TYPE),
                ("negative", CONDITIONING_TYPE),
                ("latent", LATENT_TYPE),
            ),
        ),
    )
    assert len(nodes) == len(expected)
    for node, (name, inputs, outputs) in zip(nodes, expected, strict=True):
        schema = node.schema()
        assert schema.node_type == name
        assert tuple((item.id, item.type.types[0]) for item in schema.inputs) == inputs
        assert tuple((item.id, item.type.types[0]) for item in schema.outputs) == outputs
        assert all(item.required for item in schema.inputs)
        assert schema_from_wire(schema_to_wire(schema)) == schema
        assert NODES.count(node) == 1


def test_ltx_image_conditioning_keeps_frame_coverage_and_source_metadata() -> None:
    import json

    import torch
    from dinkster_api.v1 import initialize_inference_process
    from dinkster_latent.image_dimensions import GetLatentSize

    initialize_inference_process()
    from dinkster_inference.ldm.lightricks.vae.causal_video_autoencoder import VideoVAE
    from dinkster_inference.sd import VAE

    config = {
        "dims": 3,
        "latent_channels": 128,
        "patch_size": 4,
        "encoder_base_channels": 8,
        "decoder_base_channels": 8,
        "norm_layer": "pixel_norm",
        "latent_log_var": "uniform",
        "encoder_blocks": [["compress_all", 1]] * 3,
        "decoder_blocks": [["compress_all", 1]] * 3 + [["res_x", 1]],
        "causal_decoder": False,
    }
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(71)
        codec = VideoVAE(config=config)
        for parameter in codec.parameters():
            torch.nn.init.uniform_(parameter, -0.02, 0.02)
    codec.per_channel_statistics.get_buffer("std-of-means").fill_(1)
    codec.per_channel_statistics.get_buffer("mean-of-means").zero_()
    vae = VAE(
        sd=codec.state_dict(),
        metadata={"config": json.dumps({"vae": config})},
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    image = torch.linspace(0, 1, 64 * 96 * 3).reshape(1, 64, 96, 3)
    replacement = image.flip(2)
    encoded, replacement_encoded = vae.encode(image), vae.encode(replacement)
    assert torch.isfinite(encoded).all() and torch.isfinite(replacement_encoded).all()
    for requested, represented in ((9, 9), (10, 9), (17, 17), (18, 17)):
        source = cast(
            dict[str, Any],
            LTXVImgToVideo.execute(
                positive=[],
                negative=[],
                image=image,
                vae=vae,
                width=96,
                height=64,
                length=requested,
                batch_size=2,
                strength=0.75,
            )["latent"],
        )
        source["extra"] = {"keep": 19}
        before, mask_before = source["samples"].clone(), source["noise_mask"].clone()
        assert torch.equal(before[:, :, :1], encoded.expand(2, -1, -1, -1, -1))
        assert torch.count_nonzero(before[:, :, 1:]) == 0
        assert torch.equal(mask_before[:, :, :1], torch.full((2, 1, 1, 1, 1), 0.25))
        assert torch.all(mask_before[:, :, 1:] == 1)
        assert source["description"]["kind"] == "video"
        output = cast(
            dict[str, Any],
            LTXVImgToVideoInplace.execute(
                vae=vae,
                image=replacement,
                latent=source,
                strength=0.5,
            )["latent"],
        )
        info = GetLatentSize.execute(latent=output)
        assert info["picture_frames"] == represented
        assert info["pixel_width"] == 96 and info["pixel_height"] == 64
        assert output["description"] == source["description"]
        assert output["extra"] == {"keep": 19}
        assert torch.equal(
            output["samples"][:, :, :1], replacement_encoded.expand(2, -1, -1, -1, -1)
        )
        assert torch.equal(output["samples"][:, :, 1:], before[:, :, 1:])
        assert torch.all(output["noise_mask"][:, :, :1] == 0.5)
        assert torch.equal(source["samples"], before)
        assert torch.equal(source["noise_mask"], mask_before)
        unknown = {"samples": before, "extra": {"keep": 23}}
        unknown_output = cast(
            dict[str, Any],
            LTXVImgToVideoInplace.execute(
                vae=vae,
                image=image,
                latent=unknown,
                strength=0.25,
            )["latent"],
        )
        assert "description" not in unknown_output
        assert unknown_output["extra"] == {"keep": 23}
        assert (
            LTXVImgToVideoInplace.execute(
                vae=None,
                image=None,
                latent=source,
                strength=1,
                bypass=True,
            )["latent"]
            is source
        )

    from dinkster_ltx.ltx_keyframe_guides import (
        LTXVAddGeneratedKeyframes,
        LTXVGeneratedKeyframesToGuides,
        LTXVSeparateGeneratedKeyframes,
    )

    video = {**source, "samples": before[:1], "noise_mask": mask_before[:1]}
    conditioning = [[torch.zeros(1, 2, 4), {}]]
    generated = cast(
        dict[str, Any],
        LTXVAddGeneratedKeyframes.execute(
            positive=conditioning,
            negative=conditioning,
            vae=vae,
            latent=video,
            keyframes={"samples": torch.cat((encoded, replacement_encoded), dim=2)},
            frame_indices="1,9",
        ),
    )
    augmented = cast(dict[str, Any], generated["latent"])
    assert GetLatentSize.execute(latent=augmented)["picture_frames"] == 17
    assert augmented["description"]["temporal"] == {"axis": 2, "sizes": [1, 8, 8, 0, 0]}
    separated = cast(
        dict[str, Any],
        LTXVSeparateGeneratedKeyframes.execute(
            positive=generated["positive"],
            negative=generated["negative"],
            latent=augmented,
        ),
    )
    restored = cast(dict[str, Any], separated["latent"])
    assert GetLatentSize.execute(latent=restored)["picture_frames"] == 17
    assert restored["description"]["temporal"] == {"axis": 2, "sizes": [1, 8, 8]}
    torch.testing.assert_close(restored["samples"], before[:1], atol=0, rtol=0)
    torch.testing.assert_close(restored["noise_mask"], mask_before[:1], atol=0, rtol=0)
    converted = LTXVGeneratedKeyframesToGuides.execute(
        positive=separated["positive"],
        negative=separated["negative"],
        vae=vae,
        latent=restored,
        keyframes=separated["keyframes"],
        strength=0.75,
    )
    guided = cast(dict[str, Any], converted["latent"])
    assert GetLatentSize.execute(latent=guided)["picture_frames"] == 17
    assert guided["description"]["temporal"] == {"axis": 2, "sizes": [1, 8, 8, 0, 0]}
    torch.testing.assert_close(guided["samples"][:, :, :3], before[:1], atol=0, rtol=0)
    torch.testing.assert_close(video["samples"], before[:1], atol=0, rtol=0)
    assert video["description"] == {
        "kind": "video",
        "temporal": {"axis": 2, "first": 1, "stride": 8},
    }
    pictures = cast(
        dict[str, Any],
        LTXVSeparateGeneratedKeyframes.execute(
            positive=generated["positive"],
            negative=generated["negative"],
            latent=augmented,
            keyframes_to_batch=True,
        )["keyframes"],
    )
    info = GetLatentSize.execute(latent=pictures)
    assert info["is_video"] is False
    assert info["picture_frames"] == 1
    assert info["batch_size"] == 2
    assert (info["pixel_height"], info["pixel_width"]) == (64, 96)
    for sample, reference in zip(
        pictures["samples"].split(1), (encoded, replacement_encoded), strict=True
    ):
        torch.testing.assert_close(sample, reference, atol=0, rtol=0)
