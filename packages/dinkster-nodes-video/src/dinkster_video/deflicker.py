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
            display_name="Video deflicker",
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
                    "details",
                    label="Details",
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
        frames: Any = materialize_image(images)
        if strength == 0:
            return cls.outputs(IMAGE=frames)
        frames = match_image_channels(
            [frames], kind="preserve", needs_color=True, node="Video deflicker"
        )[0]
        guide_frames = None
        if guide is not None:
            guide_frames = match_batch_counts(
                match_image_channels(
                    [materialize_image(guide)], kind="color", node="Video deflicker"
                ),
                if_counts_differ,
                count=len(frames),
            )[0]
        initialize_inference_process()
        implementation = importlib.import_module("dinkster_video._deflicker")
        result = implementation.deflicker(
            optical_flow,
            frames[..., :3],
            strength,
            direction,
            threshold,
            guide_frames,
        )
        if frames.shape[-1] == 4:
            torch = importlib.import_module("torch")
            result = torch.cat((result, frames[..., 3:].to(result)), dim=-1)
        return cls.outputs(IMAGE=result)
