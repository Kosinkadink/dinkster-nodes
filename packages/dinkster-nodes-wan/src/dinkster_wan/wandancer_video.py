from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    AUDIO_ENCODER_OUTPUT_TYPE,
    CLIP_VISION_OUTPUT_TYPE,
    CONDITIONING_TYPE,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    MASK_TYPE,
    VAE_TYPE,
    Formula,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_clip_vision_output,
    materialize_image,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.video_latent import empty_video_latent, video_length_note

_CONDITIONING = TypeExpr.concrete(CONDITIONING_TYPE)

_VISION = TypeExpr.concrete(CLIP_VISION_OUTPUT_TYPE)

_INT = TypeExpr.concrete(CORE_INT)


class WanDancerVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.wan_dancer_video",
            category="model/conditioning/wan/dancer",
            body=(
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input("vae", TypeExpr.concrete(VAE_TYPE)),
                Input("width", _INT, default=480, widget=NumberWidget(min=16, max=16384, step=16)),
                Input("height", _INT, default=832, widget=NumberWidget(min=16, max=16384, step=16)),
                Input(
                    "length",
                    _INT,
                    default=149,
                    widget=NumberWidget(min=1, max=16384, step=4),
                    value_note=video_length_note(4),
                    tooltip="The number of frames in the generated video. "
                    "Should stay 149 for WanDancer.",
                ),
                Input(
                    "clip_vision_output",
                    _VISION,
                    required=False,
                    tooltip="The CLIP vision embeds for the first frame.",
                ),
                Input(
                    "clip_vision_output_ref",
                    _VISION,
                    required=False,
                    tooltip="The CLIP vision embeds for the reference image.",
                ),
                Input(
                    "start_image",
                    TypeExpr.concrete(IMAGE_TYPE),
                    required=False,
                    tooltip="The initial image(s) to be encoded, can be any number of frames.",
                ),
                Input(
                    "mask",
                    TypeExpr.concrete(MASK_TYPE),
                    required=False,
                    tooltip="Image conditioning mask for the start image(s). White is kept, black "
                    "is "
                    "generated. Used for the local generations.",
                ),
                Input(
                    "audio_encoder_output",
                    TypeExpr.concrete(AUDIO_ENCODER_OUTPUT_TYPE),
                    required=False,
                ),
                Output("positive", _CONDITIONING, label="positive"),
                Output("negative", _CONDITIONING, label="negative"),
                Output(
                    "latent",
                    TypeExpr.concrete(LATENT_TYPE),
                    label="latent",
                    tooltip="Empty latent.",
                    declared_facts={"latent_kind": Formula('"video"')},
                ),
            ),
        )
        return with_identity_replacement(schema, "WanDancerVideo")

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        vae: Any,
        width: int,
        height: int,
        length: int,
        start_image: object | None = None,
        mask: object | None = None,
        clip_vision_output: object | None = None,
        clip_vision_output_ref: object | None = None,
        audio_encoder_output: object | None = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        utils = importlib.import_module("dinkster_inference.utils")
        latent = empty_video_latent(1, 16, length, 4, height, width, 8)
        if start_image is not None:
            start = materialize_image(start_image)
            start = utils.common_upscale(
                start[:length].movedim(-1, 1), width, height, "bilinear", "center"
            ).movedim(1, -1)
            image = torch.zeros(
                (length, height, width, start.shape[-1]), device=start.device, dtype=start.dtype
            )
            image[: start.shape[0]] = start
            encoded = vae.encode(image[:, :, :, :3])
            if mask is None:
                concat_mask = torch.ones(
                    (1, 1, latent["frame_count_latent"], encoded.shape[-2], encoded.shape[-1]),
                    device=start.device,
                    dtype=start.dtype,
                )
                concat_mask[:, :, : ((start.shape[0] - 1) // 4) + 1] = 0.0
            else:
                concat_mask = 1 - materialize_image(mask)[:length].unsqueeze(0)
                # The source swaps resize dimensions before packing the temporal mask.
                concat_mask = utils.common_upscale(
                    concat_mask, encoded.shape[-2], encoded.shape[-1], "nearest-exact", "disabled"
                )
                concat_mask = torch.cat(
                    [
                        torch.repeat_interleave(concat_mask[:, 0:1], repeats=4, dim=1),
                        concat_mask[:, 1:],
                    ],
                    dim=1,
                )
                concat_mask = concat_mask.view(
                    1, concat_mask.shape[1] // 4, 4, encoded.shape[-2], encoded.shape[-1]
                ).transpose(1, 2)
            values = {"concat_latent_image": encoded, "concat_mask": concat_mask}
            positive = conditioning_set_values(positive, values)
            negative = conditioning_set_values(negative, values)
        if clip_vision_output is not None:
            values = {
                "clip_vision_output": materialize_clip_vision_output(clip_vision_output),
                "clip_vision_output_ref": None
                if clip_vision_output_ref is None
                else materialize_clip_vision_output(clip_vision_output_ref),
            }
            positive = conditioning_set_values(positive, values)
            negative = conditioning_set_values(negative, values)
        if audio_encoder_output is not None:
            audio = materialize_latent(audio_encoder_output)
            values = {
                "audio_embed": audio["audio_feature"],
                "fps": audio["fps"],
                "audio_inject_scale": audio.get("audio_inject_scale", 1.0),
            }
            positive = conditioning_set_values(positive, values)
            negative = conditioning_set_values(negative, values)
        return cls.outputs(positive=positive, negative=negative, latent=latent)
