from __future__ import annotations

import json

from dinkster_api.v1 import Region, RegionItem, Regions
from dinkster_model_families.misc_models.moss_image import (
    MOSSImageLayoutPrompt,
)


def test_moss_layout_uses_enclosing_centralized_edges_and_text_precedence() -> None:
    regions = Regions(
        (
            (
                RegionItem(
                    Region(98, 123, 802, 666), "subject", properties={"colors": ["#abcdef"]}
                ),
                RegionItem(Region(0, 0, 1000, 1000), "caption", properties={"text": "quoted"}),
            ),
        ),
        (1000, 1000),
    )
    result = MOSSImageLayoutPrompt.execute(
        prompt="  scene  ", regions=regions, width=1001, height=601, character_boxes="1, 2"
    )["prompt"]
    assert json.loads(result) == {
        "summary": {"caption": "scene"},
        "items": [
            {
                "label": "character",
                "caption": "subject",
                "palette": ["#ABCDEF"],
                "bbox": [-227, -402, 175, 401],
            },
            {
                "label": "text",
                "caption": "caption",
                "text": "quoted",
                "bbox": [-300, -500, 301, 501],
            },
        ],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }
    assert (
        MOSSImageLayoutPrompt.execute(
            prompt="  unchanged  ", regions=Regions(((),), (1000, 1000)), width=1001, height=601
        )["prompt"]
        == "  unchanged  "
    )
