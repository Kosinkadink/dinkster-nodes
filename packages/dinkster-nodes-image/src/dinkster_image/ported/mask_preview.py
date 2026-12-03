"""Native ComfyUI mask preview node."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    IMAGE_TYPE,
    MASK_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    materialize_image,
    render_image_png,
    render_mask_png,
    report_preview,
    with_identity_replacement,
)

from ..mask_tools import array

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
                Input("image", TypeExpr.concrete(IMAGE_TYPE), required=False),
                Output("mask", _MASK, preview=True),
            ),
            emits_previews=True,
            output_node=True,
        )
        return with_identity_replacement(schema, "MaskPreview")

    @classmethod
    def execute(cls, *, mask: Any, image: Any = None) -> Mapping[str, object]:
        batch = materialize_image(mask)
        if image is None:
            preview = render_mask_png(batch)
            height, width = batch.shape[1:3]
        else:
            import numpy as np

            cv2: Any = importlib.import_module("cv2")
            pixels = array(image)[..., :3]
            masks = array(batch)
            if len(masks) not in (1, len(pixels)):
                raise ValueError("mask must have one frame or match the image count")
            overlays: list[Any] = []
            for index, frame in enumerate(pixels):
                alpha = cv2.resize(masks[index % len(masks)], (frame.shape[1], frame.shape[0]))
                alpha = np.clip(alpha[..., None], 0, 1) * 0.5
                overlays.append(frame * (1 - alpha) + np.array([1, 0, 0]) * alpha)
            preview = render_image_png(np.stack(overlays).astype(np.float32))
            height, width = pixels.shape[1:3]
        report_preview(
            preview,
            mime="image/png",
            width=int(width),
            height=int(height),
        )
        return cls.outputs(mask=mask)
