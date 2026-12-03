"""Native ComfyUI image crop and bounding-box primitive nodes."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    BOX_TYPE,
    CORE_INT,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Region,
    TypeExpr,
    with_identity_replacement,
)

_BOX = TypeExpr.concrete(BOX_TYPE)
_INT = TypeExpr.concrete(CORE_INT)
_MAX_RESOLUTION = 16_384


class PrimitiveBoundingBox(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.utilities.primitive_bounding_box",
            display_name="Bounding Box",
            category="utilities/primitive",
            body=(
                Input("x", _INT, default=0, widget=NumberWidget(min=0, max=_MAX_RESOLUTION)),
                Input("y", _INT, default=0, widget=NumberWidget(min=0, max=_MAX_RESOLUTION)),
                Input("width", _INT, default=512, widget=NumberWidget(min=1, max=_MAX_RESOLUTION)),
                Input("height", _INT, default=512, widget=NumberWidget(min=1, max=_MAX_RESOLUTION)),
                Output("BOUNDING_BOX", _BOX),
            ),
        )
        return with_identity_replacement(schema, "PrimitiveBoundingBox")

    @classmethod
    def execute(cls, *, x: int, y: int, width: int, height: int) -> Mapping[str, object]:
        return cls.outputs(BOUNDING_BOX=Region(x=x, y=y, width=width, height=height))
