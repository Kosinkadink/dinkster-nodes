"""Camera measurements from MoGe geometry."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_FLOAT,
    GEOMETRY_TYPE,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    materialize_vision_packet,
    with_identity_replacement,
)


class MoGeGeometryToFOV(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.moge.mo_ge_geometry_to_fov",
            display_name="Get FoV from MoGe Geometry",
            description="Derive the field of view and focal length from MoGe intrinsics.",
            category="image/geometry estimation",
            body=(
                Input("moge_geometry", TypeExpr.concrete(GEOMETRY_TYPE), label="geometry"),
                Input(
                    "axis",
                    TypeExpr.concrete(CORE_COMBO),
                    default="vertical",
                    widget=ComboWidget(("vertical", "horizontal", "diagonal")),
                    tooltip="'vertical' (fov_y), 'horizontal' (fov_x), or 'diagonal'.",
                ),
                Input(
                    "unit",
                    TypeExpr.concrete(CORE_COMBO),
                    default="degrees",
                    widget=ComboWidget(("degrees", "radians")),
                    tooltip="Output unit for the FOV.",
                ),
                Output("fov", TypeExpr.concrete(CORE_FLOAT)),
                Output("focal_pixels", TypeExpr.concrete(CORE_FLOAT)),
            ),
        )
        return with_identity_replacement(schema, "MoGeGeometryToFOV")

    @classmethod
    def execute(cls, *, moge_geometry: object, axis: str, unit: str) -> Mapping[str, object]:
        value = materialize_vision_packet(moge_geometry)
        geometry = cast("dict[str, Any]", value) if isinstance(value, dict) else {}
        intrinsics = geometry.get("intrinsics")
        if intrinsics is None:
            raise ValueError("moge_geometry has no intrinsics (panorama geometry has none).")
        if intrinsics.ndim == 3:
            intrinsics = intrinsics[0]
        source = next(
            (geometry[key] for key in ("image", "points", "depth") if key in geometry), None
        )
        if source is None:
            raise ValueError(
                "moge_geometry has no image/points/depth to read the pixel height from."
            )
        hx = 0.5 * int(source.shape[2]) / float(intrinsics[0, 0].item())
        hy = 0.5 * int(source.shape[1]) / float(intrinsics[1, 1].item())
        half_tan = {"horizontal": hx, "vertical": hy, "diagonal": math.hypot(hx, hy)}[axis]
        radians = 2.0 * math.atan(half_tan)
        fov = radians if unit == "radians" else math.degrees(radians)
        focal_pixels = float(intrinsics[1, 1].item())
        return cls.outputs(fov=fov, focal_pixels=focal_pixels)
