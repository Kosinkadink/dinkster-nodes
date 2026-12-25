"""Native image layer document construction."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    BooleanWidget,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Record,
    StringWidget,
    TypeExpr,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    composite_output_channels,
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
)
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LAYERS as _LAYERS

_BLEND_MODES = (
    "normal",
    "multiply",
    "screen",
    "overlay",
    "darken",
    "lighten",
    "color-dodge",
    "color-burn",
    "hard-light",
    "soft-light",
    "difference",
    "exclusion",
    "linear-dodge",
    "linear-burn",
    "vivid-light",
    "pin-light",
    "linear-light",
    "hard-mix",
    "subtract",
    "divide",
    "grain-extract",
    "grain-merge",
    "hue",
    "saturation",
    "color",
    "luminosity",
)


_MAX_RESOLUTION = 16_384


class AddLayer(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            "dinkster.image.add_layer",
            display_name="Add Layer",
            category="image",
            body=(
                Input(
                    "layers",
                    _LAYERS,
                    required=False,
                    tooltip="Layer stack to append to. Leave unconnected to start a new stack.",
                ),
                Input(
                    "image",
                    TypeExpr.concrete(IMAGE_TYPE),
                    tooltip="Layer content at its native size. A batch expands to consecutive "
                    "layers.",
                ),
                Input(
                    "mask",
                    TypeExpr.concrete(MASK_TYPE),
                    required=False,
                    tooltip=(
                        "Transparency mask for this layer. Masked areas (value 1) become "
                        "transparent, multiplying with any alpha channel the image already carries."
                    ),
                ),
                Input(
                    "name",
                    TypeExpr.concrete(CORE_STRING),
                    required=False,
                    default="",
                    widget=StringWidget(multiline=False),
                    tooltip="Layer name shown in the compositor editor.",
                ),
                Input(
                    "x",
                    _INT,
                    required=False,
                    default=0,
                    widget=NumberWidget(min=-_MAX_RESOLUTION, max=_MAX_RESOLUTION),
                    tooltip="Initial horizontal placement on the canvas.",
                ),
                Input(
                    "y",
                    _INT,
                    required=False,
                    default=0,
                    widget=NumberWidget(min=-_MAX_RESOLUTION, max=_MAX_RESOLUTION),
                    tooltip="Initial vertical placement on the canvas.",
                ),
                Input(
                    "opacity",
                    _FLOAT,
                    required=False,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip="Initial layer opacity.",
                ),
                Input(
                    "blend_mode",
                    TypeExpr.concrete(CORE_COMBO),
                    required=False,
                    default="normal",
                    widget=ComboWidget(options=_BLEND_MODES),
                    tooltip=(
                        "Initial blend mode, applied against the layers below. On the bottom layer "
                        "over the default transparent background, non-normal modes produce "
                        "transparency."
                    ),
                ),
                Input(
                    "rotation",
                    _FLOAT,
                    required=False,
                    default=0.0,
                    widget=NumberWidget(min=-360.0, max=360.0, step=1.0),
                    tooltip="Initial rotation in degrees, clockwise.",
                ),
                Input(
                    "width",
                    _INT,
                    required=False,
                    default=0,
                    widget=NumberWidget(min=0, max=_MAX_RESOLUTION),
                    tooltip="Initial display width. 0 keeps the image's native width.",
                ),
                Input(
                    "height",
                    _INT,
                    required=False,
                    default=0,
                    widget=NumberWidget(min=0, max=_MAX_RESOLUTION),
                    tooltip="Initial display height. 0 keeps the image's native height.",
                ),
                Input(
                    "z_index",
                    _INT,
                    required=False,
                    default=0,
                    widget=NumberWidget(min=-1000, max=1000),
                    tooltip=(
                        "Stacking override. Layers are stable-sorted by z_index; "
                        "equal values keep their list order."
                    ),
                ),
                Input(
                    "flip_h",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    required=False,
                    default=False,
                    tooltip="Flip the layer horizontally.",
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Input(
                    "flip_v",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    required=False,
                    default=False,
                    tooltip="Flip the layer vertically.",
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                batch_resize_section(counts=True, input_labels=("image", "mask")),
                Output("LAYERS", _LAYERS, tooltip="The layer stack with this layer appended."),
            ),
        )
        schema = with_identity_replacement(schema, "AddLayer")
        rule = schema.replacements[0]
        case = rule.cases[-1]
        inputs = dict(case.inputs)
        inputs.update(
            {
                "if_sizes_differ.method": MappingSource.constant("bilinear"),
                "if_sizes_differ.antialias": MappingSource.constant(False),
                "if_sizes_differ.fit": MappingSource.constant("stretch"),
            }
        )
        return replace(
            schema,
            replacements=(replace(rule, cases=(replace(case, inputs=tuple(inputs.items())),)),),
        )

    @classmethod
    def execute(
        cls,
        *,
        image: object,
        layers: object = None,
        mask: object = None,
        name: str = "",
        x: int = 0,
        y: int = 0,
        opacity: float = 1.0,
        blend_mode: str = "normal",
        rotation: float = 0.0,
        width: int = 0,
        height: int = 0,
        z_index: int = 0,
        flip_h: bool = False,
        flip_v: bool = False,
        if_sizes_differ: Record | None = None,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        original = materialize_image(image)
        image = match_image_channels([original], kind="alpha", node="Add Layer")[0]
        if mask is not None:
            image, mask = match_batch_counts(
                [image, materialize_image(mask)], if_counts_differ, count=len(cast(Any, image))
            )
            image, mask = match_media_sizes([image, mask], if_sizes_differ)
        item: dict[str, Any] = {
            "image": composite_output_channels(image, original, original),
            "type": "raster",
            "x": int(x),
            "y": int(y),
            "z_index": int(z_index),
        }
        if mask is not None:
            item["mask"] = mask
        if name:
            item["name"] = name
        if opacity != 1.0:
            item["opacity"] = float(opacity)
        if blend_mode != "normal":
            item["blend_mode"] = blend_mode
        if rotation != 0.0:
            item["rotation"] = math.radians(rotation)
        if width > 0:
            item["w"] = int(width)
        if height > 0:
            item["h"] = int(height)
        if flip_h:
            item["flip_h"] = True
        if flip_v:
            item["flip_v"] = True
        previous = cast(dict[str, Any], layers) if isinstance(layers, dict) else None
        document: dict[str, Any] = {
            "version": 1,
            "layers": [*(previous.get("layers") or []), item] if previous else [item],
        }
        canvas = previous.get("canvas") if previous else None
        if isinstance(canvas, (tuple, list)):
            dimensions = cast(Sequence[object], canvas)
            if len(dimensions) == 2:
                # The reference accepts numeric dimensions, not booleans or numeric strings.
                w, h = (
                    int(value)
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                    else 0
                    for value in dimensions
                )
                if w > 0 and h > 0:
                    document["canvas"] = (w, h)
        return cls.outputs(LAYERS=document)
