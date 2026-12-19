"""Image-edit and reference-latent conditioning nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    IMAGE_TYPE,
    VAE_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT


class InstructPixToPixConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.instruct_pix_to_pix_conditioning",
            category="model/conditioning/instructpix2pix",
            body=(
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input("vae", TypeExpr.concrete(VAE_TYPE)),
                Input("pixels", TypeExpr.concrete(IMAGE_TYPE)),
                Output("positive", _CONDITIONING),
                Output("negative", _CONDITIONING),
                Output("latent", _LATENT),
            ),
            occupies=("gpu",),
            display_name="InstructPix2Pix Conditioning",
        )
        return with_identity_replacement(schema, "InstructPixToPixConditioning")

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        vae: Any,
        pixels: object,
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        image: Any = materialize_image(pixels)
        height = (image.shape[1] // 8) * 8
        width = (image.shape[2] // 8) * 8
        if image.shape[1] != height or image.shape[2] != width:
            top = (image.shape[1] % 8) // 2
            left = (image.shape[2] % 8) // 2
            image = image[:, top : height + top, left : width + left, :]
        encoded = vae.encode(image)
        return cls.outputs(
            positive=[
                [text, {**metadata, "concat_latent_image": encoded}] for text, metadata in positive
            ],
            negative=[
                [text, {**metadata, "concat_latent_image": encoded}] for text, metadata in negative
            ],
            latent={"samples": torch.zeros_like(encoded)},
        )
