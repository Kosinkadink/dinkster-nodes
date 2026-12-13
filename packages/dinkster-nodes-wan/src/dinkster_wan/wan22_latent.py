from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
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
from dinkster_pack_helpers.video_latent import empty_video_latent, video_length_note

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)

_INT = TypeExpr.concrete(CORE_INT)

_LATENT = TypeExpr.concrete(LATENT_TYPE)

_VAE = TypeExpr.concrete(VAE_TYPE)


class Wan22ImageToVideoLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.wan22_image_to_video_latent",
            category="model/conditioning/wan",
            body=(
                Input("vae", _VAE),
                Input("width", _INT, default=1280, widget=NumberWidget(min=32, max=16384, step=32)),
                Input("height", _INT, default=704, widget=NumberWidget(min=32, max=16384, step=32)),
                Input(
                    "length",
                    _INT,
                    default=49,
                    widget=NumberWidget(min=1, max=16384, step=4),
                    value_note=video_length_note(4),
                ),
                Input("batch_size", _INT, default=1, widget=NumberWidget(min=1, max=4096)),
                Input("start_image", _IMAGE, required=False),
                Output("LATENT", _LATENT, declared_facts={"latent_kind": Formula('"video"')}),
            ),
        )
        return with_identity_replacement(schema, "Wan22ImageToVideoLatent")

    @classmethod
    def execute(
        cls,
        *,
        vae: Any,
        width: int,
        height: int,
        length: int,
        batch_size: int,
        start_image: object | None = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        result = empty_video_latent(1, 48, length, 4, height, width, 16)
        latent = cast(Any, result["samples"])
        if start_image is None:
            return cls.outputs(LATENT=result)

        utils = importlib.import_module("dinkster_inference.utils")
        image = materialize_image(start_image)[:length]
        image = utils.common_upscale(
            image.movedim(-1, 1), width, height, "bilinear", "center"
        ).movedim(1, -1)
        latent_temp = vae.encode(image)
        mask = torch.ones(
            (1, 1, latent.shape[-3], latent.shape[-2], latent.shape[-1]),
            device=management.intermediate_device(),
        )
        latent[:, :, : latent_temp.shape[-3]] = latent_temp
        mask[:, :, : latent_temp.shape[-3]] = 0.0
        latent_formats = importlib.import_module("dinkster_inference.latent_formats")
        latent = latent_formats.Wan22().process_out(latent) * mask + latent * (1.0 - mask)
        return cls.outputs(
            LATENT={
                **result,
                "samples": latent.repeat((batch_size,) + (1,) * (latent.ndim - 1)),
                "noise_mask": mask.repeat((batch_size,) + (1,) * (mask.ndim - 1)),
            }
        )
