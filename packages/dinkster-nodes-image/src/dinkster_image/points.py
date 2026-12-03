"""Text interchange for ordered pixel positions and per-frame tracks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import cast

from dinkster_api.v1 import (
    CORE_INT,
    CORE_STRING,
    POINTS_TYPE,
    InputSpec,
    Node,
    NodeSchema,
    NumberWidget,
    OutputSpec,
    Points,
    StringWidget,
    TypeExpr,
    coerce_points,
)

_INT = TypeExpr.concrete(CORE_INT)
_STRING = TypeExpr.concrete(CORE_STRING)
_POINTS = TypeExpr.concrete(POINTS_TYPE)


class TextToPoints(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.text_to_points",
            display_name="Text to points",
            category="image/points",
            inputs=(
                InputSpec("text", _STRING, default="[]", widget=StringWidget(multiline=True)),
                InputSpec("width", _INT, default=832, widget=NumberWidget(min=1)),
                InputSpec("height", _INT, default=480, widget=NumberWidget(min=1)),
            ),
            outputs=(OutputSpec("points", _POINTS),),
        )

    @classmethod
    def execute(cls, *, text: str, width: int = 832, height: int = 480) -> Mapping[str, object]:
        text = text.strip()
        frames: list[object]
        if text.startswith("["):
            raw: object = json.loads(text)
            if not isinstance(raw, list):
                raise ValueError("points text must contain a JSON array")
            items = cast("list[object]", raw)
            frames = items if items and isinstance(items[0], list) else [items]
        elif not text:
            frames = [[]]
        else:
            pairs = [pair.strip().split(",") for pair in text.split(";")]
            if any(len(pair) != 2 for pair in pairs):
                raise ValueError("points text must contain x,y pairs separated by semicolons")
            frames = [[{"x": float(x), "y": float(y)} for x, y in pairs]]
        return cls.outputs(
            points=coerce_points({"width": width, "height": height, "frames": frames})
        )


class PointsToText(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.points_to_text",
            display_name="Points to text",
            category="image/points",
            inputs=(InputSpec("points", _POINTS),),
            outputs=(
                OutputSpec("text", _STRING),
                OutputSpec("width", _INT),
                OutputSpec("height", _INT),
            ),
        )

    @classmethod
    def execute(cls, *, points: Points) -> Mapping[str, object]:
        value = coerce_points(points)
        frames = [[point.to_record() for point in frame] for frame in value.frames]
        return cls.outputs(
            text=json.dumps(frames[0] if len(frames) == 1 else frames, allow_nan=False),
            width=value.width,
            height=value.height,
        )
