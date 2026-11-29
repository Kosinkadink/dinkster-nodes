"""Native ComfyUI mask preview node."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    MASK_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    materialize_image,
    render_mask_png,
    report_preview,
    with_identity_replacement,
)

_MASK = TypeExpr.concrete(MASK_TYPE)


class MaskPreview(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.mask_preview",
            display_name="Preview Mask",
            description="Preview the masks without saving them to the ComfyUI output directory.",
            category="image/mask",
            search_terms=(
                "preview",
                "preview mask",
                "show mask",
                "view mask",
                "inspect mask",
                "debug mask",
            ),
            body=(
                Input("mask", _MASK),
                Output("mask", _MASK, preview=True),
            ),
            emits_previews=True,
            output_node=True,
        )
        return with_identity_replacement(schema, "MaskPreview")

    @classmethod
    def execute(cls, *, mask: Any) -> Mapping[str, object]:
        batch = materialize_image(mask)
        report_preview(
            render_mask_png(batch),
            mime="image/png",
            width=int(batch.shape[2]),
            height=int(batch.shape[1]),
        )
        return cls.outputs(mask=mask)
