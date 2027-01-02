"""Native ComfyUI VAE inpainting and conditioning nodes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    BooleanWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import MASK as _MASK
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.inpaint import gray_masked_pixels, inpaint_pixels_and_mask


class InpaintModelConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.conditioning.inpaint_model_conditioning",
                display_name="Inpaint Model Conditioning",
                category="model/conditioning",
                body=(
                    Input("positive", _CONDITIONING),
                    Input("negative", _CONDITIONING),
                    Input("vae", _VAE),
                    Input("pixels", _IMAGE),
                    Input("mask", _MASK),
                    Input(
                        "noise_mask",
                        _BOOLEAN,
                        default=True,
                        tooltip=(
                            "On: restrict sampling to the masked area. Off: allow changes "
                            "across the image. The inpaint model receives the mask either way."
                        ),
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    Output("positive", _CONDITIONING),
                    Output("negative", _CONDITIONING),
                    Output("latent", _LATENT),
                ),
                occupies=("gpu",),
            ),
            "InpaintModelConditioning",
        )

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        vae: Any,
        pixels: object,
        mask: object,
        noise_mask: bool = True,
    ) -> Mapping[str, object]:
        image_value: Any = materialize_image(pixels)
        cropped_pixels, cropped_mask = inpaint_pixels_and_mask(
            image_value, materialize_image(mask), 8
        )
        concat_latent = vae.encode(gray_masked_pixels(cropped_pixels, cropped_mask))
        original_latent = vae.encode(image_value)
        values = {"concat_latent_image": concat_latent, "concat_mask": cropped_mask}
        latent: dict[str, object] = {"samples": original_latent}
        if noise_mask:
            latent["noise_mask"] = cropped_mask
        return cls.outputs(
            positive=conditioning_set_values(positive, values),
            negative=conditioning_set_values(negative, values),
            latent=latent,
        )
