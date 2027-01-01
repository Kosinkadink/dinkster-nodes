"""Points clicked on a picture of the frame they belong to."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    Choice,
    CustomWidgetDescriptor,
    Editor,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    coerce_points,
    materialize_image,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import POINTS as _POINTS

_EMPTY_POINTS: dict[str, Any] = {"width": 512, "height": 512, "frames": [[]]}


def _side(name: str) -> Input:
    return Input(name, _INT, default=512, widget=NumberWidget(min=1, max=16384, step=1))


class PointsPicture(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "dinkster.image.points",
            display_name="Points",
            category="image/points",
            description="Positions clicked on a picture of the frame, in order.",
            body=(
                Choice(
                    "size",
                    default="typed",
                    options=(
                        Option("typed", rows=(_side("width"), _side("height"))),
                        Option("image", rows=(Input("image", _IMAGE),)),
                    ),
                ),
                Editor(
                    "picture",
                    CustomWidgetDescriptor(
                        "SHAPE",
                        {"unfolded": True, "points": True},
                        reads={
                            "image": "size.image",
                            "frame_width": "size.width",
                            "frame_height": "size.height",
                        },
                        writes={"points": "placed"},
                    ),
                ),
                Input(
                    "placed",
                    _POINTS,
                    default=_EMPTY_POINTS,
                    hidden=True,
                    pin=False,
                ),
                Output("points", _POINTS),
            ),
            search_terms=("click points", "spline editor", "coordinates"),
        )

    @classmethod
    def execute(cls, *, size: Record, placed: object) -> Mapping[str, object]:
        """The points at the frame's size: placed on another size, they are scaled."""
        dimensions = dict[str, Any](size)
        if size.key == "image":
            height, width = materialize_image(dimensions["image"]).shape[1:3]
        else:
            width, height = int(dimensions["width"]), int(dimensions["height"])
        return cls.outputs(points=coerce_points(placed).scaled(int(width), int(height)))
