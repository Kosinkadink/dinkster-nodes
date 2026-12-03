"""Deterministic CPU image geometry over BHWC NumPy arrays."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
)

from .support import (
    combo_input as _combo,
)
from .types import REGION_TYPE, Region

IMAGE = TypeExpr.concrete(IMAGE_TYPE)
MASK = TypeExpr.concrete(MASK_TYPE)
REGION = TypeExpr.concrete(REGION_TYPE)
BOOLEAN = TypeExpr.concrete(CORE_BOOLEAN)
INT = TypeExpr.concrete(CORE_INT)
FLOAT = TypeExpr.concrete(CORE_FLOAT)
STRING = TypeExpr.concrete(CORE_STRING)
Rounding = Literal["floor", "round", "ceil", "expand"]


class MakeRegion(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.region.make",
            display_name="Create Region",
            category="image/region",
            body=(
                Input("x", FLOAT, required=False, default=0.0, widget=NumberWidget(step=1.0)),
                Input("y", FLOAT, required=False, default=0.0, widget=NumberWidget(step=1.0)),
                Input(
                    "width",
                    FLOAT,
                    required=False,
                    default=512.0,
                    widget=NumberWidget(min=0.0, step=1.0),
                ),
                Input(
                    "height",
                    FLOAT,
                    required=False,
                    default=512.0,
                    widget=NumberWidget(min=0.0, step=1.0),
                ),
                Output("region", REGION),
            ),
            search_terms=("bounding box", "bbox", "rectangle"),
        )

    @classmethod
    def execute(
        cls, *, x: float = 0.0, y: float = 0.0, width: float = 512.0, height: float = 512.0
    ) -> Mapping[str, object]:
        return cls.outputs(region=Region(x=x, y=y, width=width, height=height))


class RegionInfo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.region.info",
            display_name="Region Information",
            category="image/region",
            body=(
                Input("region", REGION),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        _combo(
                            "integer_rounding",
                            ("floor", "round", "ceil", "expand"),
                            "expand",
                        ),
                    ),
                ),
                Output("region", REGION),
                Output("x", FLOAT),
                Output("y", FLOAT),
                Output("width", FLOAT),
                Output("height", FLOAT),
                Output("integer_x", INT),
                Output("integer_y", INT),
                Output("integer_width", INT),
                Output("integer_height", INT),
            ),
            search_terms=("bounding box coordinates", "bbox info", "region size"),
        )

    @classmethod
    def execute(cls, *, region: Region, integer_rounding: str = "expand") -> Mapping[str, object]:
        left, top, right, bottom = _integer_region(
            region,
            cast("Rounding", integer_rounding),
            0,
        )
        return cls.outputs(
            region=region,
            x=float(region.x),
            y=float(region.y),
            width=float(region.width),
            height=float(region.height),
            integer_x=left,
            integer_y=top,
            integer_width=right - left,
            integer_height=bottom - top,
        )


def _integer_region(region: Region, rounding: Rounding, padding: int) -> tuple[int, int, int, int]:
    left = region.x - padding
    top = region.y - padding
    right = region.right + padding
    bottom = region.bottom + padding
    if rounding == "expand":
        return math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom)
    functions = {"floor": math.floor, "round": round, "ceil": math.ceil}
    function = functions.get(rounding)
    if function is None:
        raise ValueError(f"unknown region rounding mode: {rounding}")
    return function(left), function(top), function(right), function(bottom)


GEOMETRY_NODES: tuple[type[Node], ...] = (
    MakeRegion,
    RegionInfo,
)


__all__ = [
    "GEOMETRY_NODES",
    "MakeRegion",
    "RegionInfo",
]
