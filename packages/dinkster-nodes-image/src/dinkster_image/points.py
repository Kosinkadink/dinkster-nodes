"""Text interchange for ordered pixel positions and per-frame tracks."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import cast

import numpy as np
from dinkster_api.v1 import (
    BooleanWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Point,
    Points,
    StringWidget,
    coerce_points,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import POINTS as _POINTS
from dinkster_pack_helpers.declaration_types import STRING as _STRING


class TextToPoints(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.text_to_points",
            display_name="Text to points",
            category="image/points",
            body=(
                Input("text", _STRING, default="[]", widget=StringWidget(multiline=True)),
                Input("width", _INT, default=832, widget=NumberWidget(min=1)),
                Input("height", _INT, default=480, widget=NumberWidget(min=1)),
                Output("points", _POINTS, preview=True),
            ),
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
            body=(
                Input("points", _POINTS),
                Output("text", _STRING),
                Output("width", _INT),
                Output("height", _INT),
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


class PointsAlongPath(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.points_along_path",
            display_name="Points along path",
            category="image/points",
            body=(
                Input("points", _POINTS),
                Input("frames", _INT, default=81, widget=NumberWidget(min=1, step=1)),
                Input(
                    "smooth",
                    _BOOLEAN,
                    default=True,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Output("points", _POINTS, preview=True),
            ),
        )

    @classmethod
    def execute(
        cls, *, points: Points, frames: int = 81, smooth: bool = True
    ) -> Mapping[str, object]:
        path = coerce_points(points)
        if len(path.frames) != 1:
            raise ValueError("a path must contain one frame of control points")
        if frames < 1:
            raise ValueError("frames must be positive")
        controls = [point for point in path.frames[0] if point.visible]
        if not controls:
            raise ValueError("a path needs at least one visible point")
        if len(controls) == 1:
            positions = ((controls[0],),) * frames
        else:
            knots = np.arange(len(controls))
            samples = np.linspace(0, len(controls) - 1, frames)
            coordinates = np.array([(point.x, point.y) for point in controls])
            if smooth:
                from scipy.interpolate import CubicSpline

                sampled = CubicSpline(knots, coordinates, bc_type="natural")(samples)
            else:
                sampled = np.column_stack(
                    [np.interp(samples, knots, coordinates[:, axis]) for axis in (0, 1)]
                )
            positions = tuple((Point(float(x), float(y)),) for x, y in sampled)
        return cls.outputs(points=Points(path.width, path.height, positions))
