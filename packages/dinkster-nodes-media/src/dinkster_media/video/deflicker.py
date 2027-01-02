"""Motion-compensated temporal consistency with screened Poisson detail retention."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_FLOAT,
    IMAGE_TYPE,
    OPTICAL_FLOW_TYPE,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    batch_count_input,
    match_batch_counts,
    match_image_channels,
)


class VideoDeflicker(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.video.deflicker",
            display_name="Video Deflicker",
            category="video",
            search_terms=("temporal consistency", "flicker", "stabilize"),
            description=(
                "Reduce flicker along optical flow while preserving each frame's detail. "
                "An optional stable guide supplies the motion."
            ),
            body=(
                Input("optical_flow", TypeExpr.concrete(OPTICAL_FLOW_TYPE)),
                Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                Input("guide", TypeExpr.concrete(IMAGE_TYPE), required=False),
                Input(
                    "strength",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=100.0, step=0.1),
                    tooltip="Higher values remove more flicker and soften more fine detail.",
                ),
                Input(
                    "direction",
                    TypeExpr.concrete(CORE_COMBO),
                    default="bidirectional",
                    widget=ComboWidget(("bidirectional", "forward")),
                    tooltip="Bidirectional averages both passes to avoid trailing motion.",
                ),
                Input(
                    "threshold",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=0.1,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip="Larger changes are smoothed less. Zero smooths every change alike.",
                ),
                Section(
                    "advanced",
                    label="Batch Matching",
                    collapsed=True,
                    rows=(
                        replace(
                            batch_count_input(),
                            default="stop at the shorter",
                            tooltip=(
                                "stop at the shorter: pictures past the end of the guide "
                                "are passed on unchanged."
                            ),
                        ),
                    ),
                ),
                Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
            ),
        )
        return with_identity_replacement(schema, "VideoDeflicker")

    @classmethod
    def execute(
        cls,
        *,
        optical_flow: Any,
        images: object,
        strength: float,
        direction: str,
        threshold: float,
        guide: object = None,
        if_counts_differ: str = "stop at the shorter",
    ) -> Mapping[str, object]:
        image_value: Any = match_image_channels(
            [materialize_image(images)], kind="preserve", node="Video deflicker"
        )[0]
        if strength == 0:
            return cls.outputs(IMAGE=image_value)
        initialize_inference_process()
        implementation = importlib.import_module("dinkster_media.video._deflicker")
        guide_value = materialize_image(guide) if guide is not None else None
        if guide_value is not None:
            guide_value = match_batch_counts(
                [guide_value], if_counts_differ, count=len(image_value)
            )[0]
        result = implementation.deflicker(
            optical_flow,
            image_value,
            strength,
            direction,
            threshold,
            guide_value,
        )
        return cls.outputs(IMAGE=result)
