"""Native Kandinsky 5 image-to-video conditioning."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    Formula,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.video_latent import empty_video_latent, video_length_note

_CONDITIONING = TypeExpr.concrete(CONDITIONING_TYPE)

_INT = TypeExpr.concrete(CORE_INT)

_LATENT = TypeExpr.concrete(LATENT_TYPE)


class Kandinsky5ImageToVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.kandinsky5_image_to_video",
            category="model/conditioning/kandinsky",
            body=(
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input("vae", TypeExpr.concrete(VAE_TYPE)),
                Input("width", _INT, default=768, widget=NumberWidget(min=16, max=16384, step=16)),
                Input("height", _INT, default=512, widget=NumberWidget(min=16, max=16384, step=16)),
                Input(
                    "length",
                    _INT,
                    default=121,
                    widget=NumberWidget(min=1, max=16384, step=4),
                    value_note=video_length_note(4),
                ),
                Input("batch_size", _INT, default=1, widget=NumberWidget(min=1, max=4096)),
                Input("start_image", TypeExpr.concrete(IMAGE_TYPE), required=False),
                Output("positive", _CONDITIONING),
                Output("negative", _CONDITIONING),
                Output(
                    "latent",
                    _LATENT,
                    tooltip="Empty video latent",
                    declared_facts={"latent_kind": Formula('"video"')},
                ),
                Output(
                    "cond_latent",
                    _LATENT,
                    tooltip=(
                        "Clean encoded start images, used to replace the noisy start "
                        "of the model output latents"
                    ),
                ),
            ),
        )
        return with_identity_replacement(schema, "Kandinsky5ImageToVideo")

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
        batch_size: int,
        start_image: object | None = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        output_latent = empty_video_latent(batch_size, 16, length, 4, height, width, 8)
        latent: Any = output_latent["samples"]
        clean: dict[str, object] = {}
        if start_image is not None:
            image = materialize_image(start_image)[:length]
            utils = importlib.import_module("dinkster_inference.utils")
            image = utils.common_upscale(
                image.movedim(-1, 1), width, height, "bilinear", "center"
            ).movedim(1, -1)
            encoded = vae.encode(image[:, :, :, :3])
            clean["samples"] = encoded
            clean["downscale_ratio_spacial"] = 8
            clean["description"] = {
                "kind": "video",
                "temporal": {"axis": 2, "first": 1, "stride": 4},
            }
            mask = torch.ones(
                (1, 1, latent.shape[2], latent.shape[-2], latent.shape[-1]),
                device=image.device,
                dtype=image.dtype,
            )
            mask[:, :, : ((image.shape[0] - 1) // 4) + 1] = 0.0
            values = {"time_dim_replace": encoded, "concat_mask": mask}
            positive = conditioning_set_values(positive, values)
            negative = conditioning_set_values(negative, values)
        return cls.outputs(
            positive=positive, negative=negative, latent=output_latent, cond_latent=clean
        )
