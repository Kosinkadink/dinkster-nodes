"""Native ComfyUI VAE inpainting and conditioning nodes."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import MASK as _MASK
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.inpaint import gray_masked_pixels, inpaint_pixels_and_mask


class VAEEncodeForInpaint(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.vae_encode_for_inpaint",
                display_name="VAE Encode (for Inpainting)",
                category="model/latent",
                body=(
                    Input("pixels", _IMAGE),
                    Input("vae", _VAE),
                    Input("mask", _MASK),
                    Input(
                        "grow_mask_by",
                        _INT,
                        default=6,
                        widget=NumberWidget(min=0, max=64, step=1),
                    ),
                    Output("LATENT", _LATENT),
                ),
                occupies=("gpu",),
            ),
            "VAEEncodeForInpaint",
        )

    @classmethod
    def execute(
        cls, *, vae: Any, pixels: object, mask: object, grow_mask_by: int = 6
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        image_value: Any = materialize_image(pixels)
        image_value, mask_value = inpaint_pixels_and_mask(
            image_value, materialize_image(mask), vae.spacial_compression_encode()
        )
        if grow_mask_by == 0:
            mask_erosion = mask_value
        else:
            kernel = torch.ones((1, 1, grow_mask_by, grow_mask_by))
            padding = math.ceil((grow_mask_by - 1) / 2)
            mask_erosion = torch.clamp(
                torch.nn.functional.conv2d(mask_value.round(), kernel, padding=padding), 0, 1
            )
        samples = vae.encode(gray_masked_pixels(image_value, mask_value))
        return cls.outputs(
            LATENT={
                "samples": samples,
                "noise_mask": mask_erosion[
                    :, :, : image_value.shape[1], : image_value.shape[2]
                ].round(),
            }
        )
