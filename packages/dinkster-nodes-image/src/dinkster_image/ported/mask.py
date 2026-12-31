"""Core mask inversion and image conversion."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    IMAGE_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import MASK as _MASK


class MaskToImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                "dinkster.image.mask_to_image",
                display_name="Convert Mask to Image",
                tables={
                    "shared_compute_v1": {"scratch": "0", "outputs": {"IMAGE": "mask.pixels * 12"}}
                },
                category="image/mask",
                body=(
                    Input("mask", _MASK, preserve_precision=False),
                    Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE), preserve_precision=False),
                ),
            ),
            "MaskToImage",
        )

    @classmethod
    def execute(cls, *, mask: Any) -> Mapping[str, object]:
        mask = materialize_image(mask)
        result = mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])).movedim(1, -1)
        return cls.outputs(IMAGE=result.expand(-1, -1, -1, 3))


class InvertMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                "dinkster.image.invert_mask",
                display_name="Invert Mask",
                tables={
                    "shared_compute_v1": {"scratch": "0", "outputs": {"MASK": "mask.pixels * 4"}}
                },
                category="image/mask",
                body=(
                    Input("mask", _MASK, preserve_precision=False),
                    Output("MASK", _MASK, preserve_precision=False),
                ),
            ),
            "InvertMask",
        )

    @classmethod
    def execute(cls, *, mask: Any) -> Mapping[str, object]:
        return cls.outputs(MASK=1.0 - materialize_image(mask))
