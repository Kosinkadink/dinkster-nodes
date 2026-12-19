"""Native Flux image scaling and layout prompt nodes."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping

from dinkster_api.v1 import (
    REGION_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    Regions,
    StringWidget,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.layout_prompt import layout_elements, with_layout_prompt_replacement

_PREFERRED_KONTEXT_RESOLUTIONS = (
    (672, 1568),
    (688, 1504),
    (720, 1456),
    (752, 1392),
    (800, 1328),
    (832, 1248),
    (880, 1184),
    (944, 1104),
    (1024, 1024),
    (1104, 944),
    (1184, 880),
    (1248, 832),
    (1328, 800),
    (1392, 752),
    (1456, 720),
    (1504, 688),
    (1568, 672),
)


class FluxKontextImageScale(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.flux.flux_kontext_image_scale",
            category="model/conditioning/flux",
            description="This node resizes the image to one that is more optimal for flux kontext.",
            body=(
                Input("image", _IMAGE),
                Output("IMAGE", _IMAGE),
            ),
            display_name="Flux Kontext Image Scale",
        )
        return with_identity_replacement(schema, "FluxKontextImageScale")

    @classmethod
    def execute(cls, *, image: object) -> Mapping[str, object]:
        value = materialize_image(image)
        aspect_ratio = value.shape[2] / value.shape[1]
        _, width, height = min(
            (abs(aspect_ratio - width / height), width, height)
            for width, height in _PREFERRED_KONTEXT_RESOLUTIONS
        )
        initialize_inference_process()
        utils = importlib.import_module("dinkster_inference.utils")
        return cls.outputs(
            IMAGE=utils.common_upscale(
                value.movedim(-1, 1), width, height, "lanczos", "center"
            ).movedim(1, -1)
        )


class Flux3LayoutPrompt(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.flux.flux3_layout_prompt",
            display_name="FLUX 3 Image Layout Prompt",
            category="model/conditioning/flux",
            description=(
                "Appends the boxes from Create Bounding Boxes to a FLUX 3 Image prompt as its "
                "layout table."
            ),
            body=(
                Input(
                    "prompt",
                    _STRING,
                    widget=StringWidget(multiline=True, dynamic_prompts=True),
                    tooltip="The prompt text. Cite box N as <obj_N> to tie words to it.",
                ),
                Input(
                    "regions",
                    TypeExpr.concrete(REGION_TYPE),
                    tooltip=(
                        "Regions in their first-frame order. Color palettes are not used; "
                        "describe colors in the label."
                    ),
                ),
                Output("prompt", _STRING, label="prompt"),
            ),
        )
        return with_layout_prompt_replacement(schema, "Flux3LayoutPrompt")

    @classmethod
    def execute(cls, *, prompt: str, regions: Regions) -> Mapping[str, object]:
        rows: list[dict[str, object]] = []
        for index, item in enumerate(layout_elements(regions)):
            description = item.get("desc", "")
            if item.get("type") == "text" and item.get("text"):
                description = f'{description} "{item["text"]}"'.strip()
            rows.append({"id": f"obj_{index + 1}", "bbox": item["bbox"], "desc": description})
        if not rows:
            return cls.outputs(prompt=prompt)
        return cls.outputs(prompt=f"{prompt.rstrip()} {json.dumps(rows, ensure_ascii=False)}")
