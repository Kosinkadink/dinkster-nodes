from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.video_latent import empty_video_latent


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
                Input("length", _INT, default=49, widget=NumberWidget(min=1, max=16384, step=4)),
                Input("batch_size", _INT, default=1, widget=NumberWidget(min=1, max=4096)),
                Input("start_image", _IMAGE, required=False),
                Output("LATENT", _LATENT),
            ),
            occupies=("gpu",),
            display_name="Wan 2.2 Image to Video Latent",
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
        result = empty_video_latent(1, 48, length, 4, height, width, 16)
        latent = cast(Any, result["samples"])
        if start_image is None:
            # Zeros need no model, so a graph whose models run natively starts no
            # Python inference runtime here.
            return cls.outputs(LATENT=result)

        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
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
