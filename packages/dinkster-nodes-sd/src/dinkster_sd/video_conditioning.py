"""Native Stable Video image conditioning."""

from __future__ import annotations

import importlib
import secrets
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CLIP_VISION as _CLIP_VISION
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.declarations import integer_input as _integer


class SVD_img2vid_Conditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.svd_img2vid_conditioning",
            category="model/conditioning/stable video",
            body=(
                Input("clip_vision", _CLIP_VISION),
                Input("init_image", _IMAGE),
                Input("vae", _VAE),
                _integer("width", 1024, 16, 16384, step=8),
                _integer("height", 576, 16, 16384, step=8),
                _integer("video_frames", 14, 1, 4096),
                _integer("fps", 6, 1, 1024),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        _integer(
                            "motion_bucket_id",
                            127,
                            1,
                            1023,
                        ),
                        Input(
                            "augmentation_level",
                            _FLOAT,
                            default=0.0,
                            widget=NumberWidget(min=0.0, max=10.0, step=0.01),
                        ),
                    ),
                ),
                Output("positive", _CONDITIONING),
                Output("negative", _CONDITIONING),
                Output("latent", _LATENT),
            ),
            occupies=("gpu",),
            display_name="SVD Image to Video Conditioning",
        )
        return with_identity_replacement(schema, "SVD_img2vid_Conditioning")

    @classmethod
    def execute(
        cls,
        *,
        clip_vision: Any,
        init_image: object,
        vae: Any,
        width: int,
        height: int,
        video_frames: int,
        motion_bucket_id: int,
        fps: int,
        augmentation_level: float,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        image = materialize_image(init_image)
        output = clip_vision.encode_image(image)
        pooled = output.image_embeds.unsqueeze(0)
        utils = importlib.import_module("dinkster_inference.utils")
        pixels = utils.common_upscale(
            image.movedim(-1, 1), width, height, "bilinear", "center"
        ).movedim(1, -1)
        encode_pixels = pixels[:, :, :, :3]
        if augmentation_level > 0:
            # The node has no seed: each run draws from a generator of its own with fresh
            # entropy, not from the stream the whole process shares.
            generator = torch.Generator(device=pixels.device).manual_seed(secrets.randbits(64))
            noise = torch.randn(
                pixels.shape, dtype=pixels.dtype, device=pixels.device, generator=generator
            )
            encode_pixels += noise * augmentation_level
        encoded = vae.encode(encode_pixels)
        metadata = {
            "motion_bucket_id": motion_bucket_id,
            "fps": fps,
            "augmentation_level": augmentation_level,
            "concat_latent_image": encoded,
        }
        return cls.outputs(
            positive=[[pooled, metadata]],
            negative=[
                [
                    torch.zeros_like(pooled),
                    {**metadata, "concat_latent_image": torch.zeros_like(encoded)},
                ]
            ],
            latent={"samples": torch.zeros([video_frames, 4, height // 8, width // 8])},
        )
