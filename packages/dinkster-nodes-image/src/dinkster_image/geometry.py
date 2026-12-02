"""Deterministic CPU image geometry over BHWC NumPy arrays."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Literal, cast

import numpy as np
from dinkster_api.v1 import (
    ABSENT,
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    Choice,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Section,
    TypeExpr,
    Use,
)

from .migration import with_v1_migration
from .support import (
    INTERPOLATION_OPTIONS as _INTERPOLATION_OPTIONS,
)
from .support import (
    MAX_DIMENSION,
    Interpolation,
    materialized_inputs,
    with_shared,
)
from .support import (
    check_output_size as _check_output_size,
)
from .support import (
    combo_input as _combo,
)
from .support import (
    image_array as _image_array,
)
from .support import (
    mask_array as _mask_array,
)
from .support import (
    resize_array as _resize_array,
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


def _region_from_mask(mask: np.ndarray, threshold: float) -> Region:
    if not math.isfinite(threshold):
        raise ValueError(f"mask_threshold must be finite, got {threshold}")
    selected = np.any(mask > threshold, axis=0)
    rows, columns = np.nonzero(selected)
    if rows.size == 0:
        raise ValueError("mask does not contain any selected pixels")
    left, right = int(columns.min()), int(columns.max()) + 1
    top, bottom = int(rows.min()), int(rows.max()) + 1
    return Region(x=left, y=top, width=right - left, height=bottom - top)


def _crop_spatial(
    source: np.ndarray,
    left: int,
    top: int,
    right: int,
    bottom: int,
    outside: str,
    fill: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    source_height, source_width = int(source.shape[1]), int(source.shape[2])
    if outside == "comfy":
        width, height = right - left, bottom - top
        left, top = min(left, source_width - 1), min(top, source_height - 1)
        right, bottom = left + width, top + height
        output = np.ascontiguousarray(source[:, top:bottom, left:right, ...])
    elif outside == "clip":
        left, top = max(0, left), max(0, top)
        right, bottom = min(source_width, right), min(source_height, bottom)
        if right <= left or bottom <= top:
            raise ValueError("crop region does not intersect the image")
        output = np.ascontiguousarray(source[:, top:bottom, left:right, ...])
    elif outside == "pad":
        output_width, output_height = right - left, bottom - top
        output_shape = (int(source.shape[0]), output_height, output_width, *source.shape[3:])
        checked_shape = output_shape if source.ndim == 4 else (*output_shape, 1)
        _check_output_size(cast("tuple[int, ...]", checked_shape))
        output = np.full(output_shape, fill, dtype=np.float32)
        source_left, source_top = max(0, left), max(0, top)
        source_right, source_bottom = min(source_width, right), min(source_height, bottom)
        if source_right > source_left and source_bottom > source_top:
            output[
                :,
                source_top - top : source_bottom - top,
                source_left - left : source_right - left,
                ...,
            ] = source[:, source_top:source_bottom, source_left:source_right, ...]
    else:
        raise ValueError(f"unknown outside-image policy: {outside}")
    return output, (left, top, right, bottom)


class ImageCrop(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        dynamic_inputs = (
            _combo(
                "placement",
                (
                    "coordinates",
                    "top_left",
                    "top_center",
                    "top_right",
                    "right_center",
                    "bottom_right",
                    "bottom_center",
                    "bottom_left",
                    "left_center",
                    "center",
                ),
                "coordinates",
            ),
            Input("x", FLOAT, required=False, default=0.0, widget=NumberWidget(step=1.0)),
            Input("y", FLOAT, required=False, default=0.0, widget=NumberWidget(step=1.0)),
            Input(
                "width",
                FLOAT,
                required=False,
                default=0.0,
                widget=NumberWidget(min=0.0, step=1.0),
            ),
            Input(
                "height",
                FLOAT,
                required=False,
                default=0.0,
                widget=NumberWidget(min=0.0, step=1.0),
            ),
            Input(
                "fill",
                FLOAT,
                required=False,
                default=0.0,
                widget=NumberWidget(min=0.0, max=1.0, step=0.01),
            ),
            Input(
                "mask_threshold",
                FLOAT,
                required=False,
                default=0.0,
                widget=NumberWidget(min=0.0, max=1.0, step=0.01),
            ),
            Input(
                "mask_blur",
                INT,
                required=False,
                default=0,
                widget=NumberWidget(min=0, max=512, step=1),
            ),
        )
        by_id = {item.id: item for item in dynamic_inputs}

        def option(key: str, *ids: str) -> Option:
            return Option(key, rows=tuple(Use(input_id) for input_id in ids))

        return with_v1_migration(
            NodeSchema(
                node_type="dinkster.image.crop",
                version=2,
                display_name="Crop Image",
                category="image/geometry",
                body=(
                    Input("image", IMAGE),
                    Input(
                        "padding",
                        INT,
                        required=False,
                        default=0,
                        widget=NumberWidget(min=0, max=MAX_DIMENSION, step=1),
                    ),
                    with_shared(
                        Choice(
                            "source",
                            options=(
                                option("coordinates", "placement", "x", "y", "width", "height"),
                                Option(
                                    "region",
                                    rows=(Input("region", REGION), Use("mask"), Use("mask_blur")),
                                ),
                                Option(
                                    "mask",
                                    rows=(
                                        Use("mask", required=True),
                                        Use("mask_threshold"),
                                        Use("mask_blur"),
                                    ),
                                ),
                            ),
                            default="coordinates",
                        ),
                        {**by_id, "mask": Input("mask", MASK, required=False, default=None)},
                    ),
                    with_shared(
                        Choice(
                            "outside",
                            options=(
                                option("clip"),
                                option("pad", "fill"),
                                option("comfy"),
                            ),
                            default="clip",
                        ),
                        by_id,
                    ),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            _combo(
                                "rounding",
                                ("floor", "round", "ceil", "expand"),
                                "expand",
                            ),
                        ),
                    ),
                    Output("image", IMAGE, preview=True),
                    Output("mask", MASK, optional=True, preview=True),
                    Output("region", REGION),
                ),
                search_terms=(
                    "ImageCrop",
                    "ImageCrop+",
                    "Crop (mtb)",
                    "BatchCropFromMask",
                    "image inset crop",
                ),
            )
        )

    @classmethod
    @materialized_inputs
    def execute(
        cls,
        *,
        image: object,
        source: str | None = None,
        region: Region | None = None,
        mask: object | None = None,
        placement: str = "coordinates",
        x: float = 0.0,
        y: float = 0.0,
        width: float = 0.0,
        height: float = 0.0,
        padding: int = 0,
        rounding: str = "expand",
        outside: str = "clip",
        fill: float = 0.0,
        mask_threshold: float = 0.0,
        mask_blur: int = 0,
    ) -> Mapping[str, object]:
        if not math.isfinite(fill):
            raise ValueError(f"fill must be finite, got {fill}")
        if source not in (None, "coordinates", "region", "mask"):
            raise ValueError(f"unknown crop source: {source}")
        image_array = _image_array(image)
        source_height, source_width = int(image_array.shape[1]), int(image_array.shape[2])
        source_mask: np.ndarray | None = None
        if mask is not None:
            source_mask = _mask_array(mask)
            if source_mask.shape[1:3] != image_array.shape[1:3]:
                raise ValueError("mask dimensions must match image dimensions")
            source_mask = _broadcast_batch(source_mask, int(image_array.shape[0]), "mask")
            if mask_blur > 0:
                source_mask = _gaussian_blur_mask(source_mask, mask_blur // 2)
            elif mask_blur < 0:
                raise ValueError("mask_blur must be non-negative")
        if source == "region":
            if region is None:
                raise ValueError("region crop requires a region")
            selected = region
        elif source == "mask":
            if source_mask is None:
                raise ValueError("mask crop requires a mask")
            selected = _region_from_mask(source_mask, mask_threshold)
        elif source is None and region is not None:
            selected = region
        elif source is None and source_mask is not None:
            selected = _region_from_mask(source_mask, mask_threshold)
        else:
            if placement != "coordinates":
                selected_width = min(source_width, width)
                selected_height = min(source_height, height)
                if selected_width <= 0 or selected_height <= 0:
                    raise ValueError("placed crop width and height must be positive")
                center_x = round((source_width - selected_width) / 2)
                center_y = round((source_height - selected_height) / 2)
                origins = {
                    "top_left": (0, 0),
                    "top_center": (center_x, 0),
                    "top_right": (source_width - selected_width, 0),
                    "right_center": (source_width - selected_width, center_y),
                    "bottom_right": (
                        source_width - selected_width,
                        source_height - selected_height,
                    ),
                    "bottom_center": (center_x, source_height - selected_height),
                    "bottom_left": (0, source_height - selected_height),
                    "left_center": (0, center_y),
                    "center": (center_x, center_y),
                }
                origin = origins.get(placement)
                if origin is None:
                    raise ValueError(f"unknown crop placement: {placement}")
                x, y = origin[0] + x, origin[1] + y
                width, height = selected_width, selected_height
            selected = Region(
                x=x,
                y=y,
                width=source_width - x if width == 0 else width,
                height=source_height - y if height == 0 else height,
            )
        left, top, right, bottom = _integer_region(selected, cast("Rounding", rounding), padding)
        if right <= left or bottom <= top:
            raise ValueError(f"crop region is empty after rounding: {(left, top, right, bottom)}")
        output, (left, top, right, bottom) = _crop_spatial(
            image_array, left, top, right, bottom, outside, fill
        )
        output_mask: object = ABSENT
        if source_mask is not None:
            output_mask, _ = _crop_spatial(
                source_mask,
                left,
                top,
                right,
                bottom,
                outside,
                0.0,
            )
        used = Region(x=left, y=top, width=right - left, height=bottom - top)
        return cls.outputs(image=output, mask=output_mask, region=used)


def _broadcast_batch(array: np.ndarray, batch: int, subject: str) -> np.ndarray:
    if array.shape[0] == batch:
        return array
    if array.shape[0] == 1:
        return np.broadcast_to(array, (batch, *array.shape[1:]))
    raise ValueError(f"{subject} batch must be 1 or {batch}, got {array.shape[0]}")


def _gaussian_blur_mask(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius < 1:
        return mask
    if radius >= mask.shape[1] or radius >= mask.shape[2]:
        raise ValueError("blur kernel exceeds the image dimensions")
    sigma = 0.3 * radius + 0.5
    coordinates = np.arange(-radius, radius + 1, dtype=np.float32)
    kernel = np.exp(-0.5 * np.square(coordinates / sigma), dtype=np.float32)
    kernel /= kernel.sum(dtype=np.float32)

    horizontal = np.pad(mask, ((0, 0), (0, 0), (radius, radius)), mode="reflect")
    horizontal_windows = np.lib.stride_tricks.sliding_window_view(
        horizontal,
        kernel.size,
        axis=2,
    )
    horizontal_blur = np.einsum(
        "bhwk,k->bhw",
        horizontal_windows,
        kernel,
        dtype=np.float32,
    )
    vertical = np.pad(horizontal_blur, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
    vertical_windows = np.lib.stride_tricks.sliding_window_view(
        vertical,
        kernel.size,
        axis=1,
    )
    return np.einsum(
        "bhwk,k->bhw",
        vertical_windows,
        kernel,
        dtype=np.float32,
    )


class ImageUncrop(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.uncrop",
            display_name="Uncrop Image",
            category="image/geometry",
            body=(
                Input("base", IMAGE),
                Input("crop", IMAGE),
                Input("region", REGION),
                Input("mask", MASK, required=False, default=None),
                Input(
                    "opacity",
                    FLOAT,
                    required=False,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "border_blending",
                            FLOAT,
                            required=False,
                            default=0.0,
                            widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                        ),
                        _combo(
                            "rounding",
                            ("floor", "round", "ceil", "expand"),
                            "expand",
                        ),
                        _combo(
                            "interpolation",
                            _INTERPOLATION_OPTIONS,
                            "bilinear",
                        ),
                        _combo(
                            "outside",
                            ("error", "ignore"),
                            "error",
                        ),
                    ),
                ),
                Output("image", IMAGE, preview=True),
            ),
            search_terms=(
                "stitch crop",
                "BatchUncrop",
                "ImageUncropByMask",
                "Uncrop (mtb)",
                "InpaintStitchImproved",
                "easy imageUncropFromBBOX",
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        base: object,
        crop: object,
        region: Region,
        mask: object | None = None,
        opacity: float = 1.0,
        border_blending: float = 0.0,
        rounding: str = "expand",
        interpolation: str = "bilinear",
        outside: str = "error",
    ) -> Mapping[str, object]:
        if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
            raise ValueError(f"opacity must be between 0 and 1, got {opacity}")
        if not math.isfinite(border_blending) or not 0.0 <= border_blending <= 1.0:
            raise ValueError(f"border_blending must be between 0 and 1, got {border_blending}")
        if outside not in ("error", "ignore"):
            raise ValueError(f"unknown uncrop outside-image policy: {outside}")
        base_array = _image_array(base, subject="base")
        crop_array = _image_array(crop, subject="crop")
        if base_array.shape[3] != crop_array.shape[3]:
            raise ValueError(
                "base and crop channels must match, got "
                f"{base_array.shape[3]} and {crop_array.shape[3]}"
            )
        left, top, right, bottom = _integer_region(region, cast("Rounding", rounding), padding=0)
        target_width, target_height = right - left, bottom - top
        if target_width < 1 or target_height < 1:
            raise ValueError("uncrop region must have positive dimensions")
        if crop_array.shape[1:3] != (target_height, target_width):
            crop_array = _resize_array(
                crop_array,
                target_width,
                target_height,
                cast("Interpolation", interpolation),
            )
        mask_array: np.ndarray | None = None
        if mask is not None:
            mask_array = _mask_array(mask)
            if mask_array.shape[1:3] != (target_height, target_width):
                mask_array = _resize_array(
                    mask_array,
                    target_width,
                    target_height,
                    cast("Interpolation", interpolation),
                )
        batch = max(
            int(base_array.shape[0]),
            int(crop_array.shape[0]),
            1 if mask_array is None else int(mask_array.shape[0]),
        )
        output = np.array(_broadcast_batch(base_array, batch, "base"), copy=True)
        crop_array = _broadcast_batch(crop_array, batch, "crop")
        if mask_array is not None:
            mask_array = _broadcast_batch(mask_array, batch, "mask")
        base_height, base_width = int(output.shape[1]), int(output.shape[2])
        destination_left, destination_top = max(0, left), max(0, top)
        destination_right, destination_bottom = min(base_width, right), min(base_height, bottom)
        if destination_right <= destination_left or destination_bottom <= destination_top:
            if outside == "ignore":
                return cls.outputs(image=np.ascontiguousarray(output))
            raise ValueError("uncrop region does not intersect the base image")
        source_left, source_top = destination_left - left, destination_top - top
        source_right = source_left + destination_right - destination_left
        source_bottom = source_top + destination_bottom - destination_top
        source = crop_array[:, source_top:source_bottom, source_left:source_right, :]
        if mask_array is None:
            alpha = np.full((*source.shape[:3], 1), opacity, dtype=np.float32)
        else:
            alpha = (
                np.clip(
                    mask_array[:, source_top:source_bottom, source_left:source_right, None],
                    0.0,
                    1.0,
                )
                * opacity
            )
        blend_radius = int(max(target_width, target_height) * border_blending * 0.5)
        if blend_radius > 0:
            blend_mask = np.zeros((batch, base_height, base_width), dtype=np.float32)
            blend_mask[
                :,
                destination_top:destination_bottom,
                destination_left:destination_right,
            ] = 1.0
            blurred = _gaussian_blur_mask(blend_mask, blend_radius)
            alpha *= blurred[
                :,
                destination_top:destination_bottom,
                destination_left:destination_right,
                None,
            ]
        destination = output[
            :, destination_top:destination_bottom, destination_left:destination_right, :
        ]
        output[:, destination_top:destination_bottom, destination_left:destination_right, :] = (
            source * alpha + destination * (1.0 - alpha)
        )
        return cls.outputs(image=np.ascontiguousarray(output))


GEOMETRY_NODES: tuple[type[Node], ...] = (
    MakeRegion,
    RegionInfo,
    ImageCrop,
    ImageUncrop,
)


__all__ = [
    "GEOMETRY_NODES",
    "ImageCrop",
    "ImageUncrop",
    "MakeRegion",
    "RegionInfo",
]
