"""Shared implementation helpers for first-party image and mask nodes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import wraps
from typing import Any, ParamSpec, TypeVar, cast

import numpy as np
from dinkster_api.v1 import (
    IMAGE_WORKING_SET_LIMIT_BYTES,
    Choice,
    ComboWidget,
    EditedMedia,
    Input,
    NumberChain,
    NumberWidget,
    Record,
    SlotValue,
    TypeExpr,
    Use,
    append_media_edits,
    edited_image_from_array,
    edited_mask_from_array,
    is_edited_image,
    is_edited_mask,
    is_edited_media,
    parse_color,
)
from dinkster_pack_helpers.declaration_types import COMBO as COMBO

MAX_IMAGE_BYTES = IMAGE_WORKING_SET_LIMIT_BYTES
MAX_DIMENSION = 16_384


P = ParamSpec("P")
R = TypeVar("R")


def normalize_mask_polarity(value: str) -> str:
    """Accept legacy values delivered through migrated connected controls."""
    return {
        "opacity": "coverage",
        "mask_is_opacity": "coverage",
        "mask_is_transparency": "transparency",
    }.get(value, value)


def combo_input(
    id: str,
    options: tuple[str, ...],
    default: str,
    *,
    display_name: str = "",
    hidden: bool = False,
) -> Input:
    return Input(
        id,
        COMBO,
        required=False,
        default=default,
        widget=ComboWidget(options=options),
        label=display_name,
        hidden=hidden,
    )


def materialized_inputs(function: Callable[P, R]) -> Callable[P, R]:
    """Let an explicit execute signature take each chosen option's rows by their own ids.

    A choice becomes its chosen key under the choice's id, and the option's rows
    (and the choices inside it) follow under their own ids; a type choice becomes
    its value and its rows."""

    @wraps(function)
    def wrapped(*args: object, **inputs: object) -> R:
        projected: dict[str, object] = {}

        def add(input_id: str, value: object) -> None:
            if input_id in projected:
                raise ValueError(f"dynamic inputs project duplicate id {input_id!r}")
            if isinstance(value, Record):
                projected[input_id] = value.key
                for row, row_value in value.items():
                    add(row, row_value)
            elif isinstance(value, SlotValue):
                projected[input_id] = value.value
                for option, option_value in value.options.items():
                    add(option, option_value)
            else:
                projected[input_id] = value

        for input_id, value in inputs.items():
            add(input_id, value)
        return cast("Callable[..., R]", function)(*args, **projected)

    return cast("Callable[P, R]", wrapped)


def number_input(
    id: str,
    type_expr: TypeExpr,
    default: int | float,
    *,
    minimum: int | float | None = None,
    maximum: int | float | None = None,
    step: int | float | None = None,
    hidden: bool = False,
    seed: bool = False,
    chain: NumberChain | None = None,
) -> Input:
    return Input(
        id,
        type_expr,
        required=False,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step, chain=chain),
        hidden=hidden,
        seed=seed,
    )


def check_output_size(shape: tuple[int, ...]) -> None:
    if any(size < 1 for size in shape):
        raise ValueError(f"output dimensions must be positive, got {shape}")
    if any(size > MAX_DIMENSION for size in shape[-3:-1]):
        raise ValueError(f"output dimensions exceed {MAX_DIMENSION}: {shape}")
    if math.prod(shape) * np.dtype(np.float32).itemsize > MAX_IMAGE_BYTES:
        raise ValueError(f"output exceeds the {MAX_IMAGE_BYTES}-byte image operation limit")


def validate_canvas(width: int, height: int, batch_size: int, channels: int = 1) -> None:
    if not 1 <= width <= MAX_DIMENSION or not 1 <= height <= MAX_DIMENSION:
        raise ValueError(f"width and height must be between 1 and {MAX_DIMENSION}")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    check_output_size((batch_size, height, width, channels))


def indexed_family_values(
    values: Mapping[str, object],
    *,
    count: int,
    member_prefix: str,
    subject: str,
) -> list[object | None]:
    """Order an indexed input family and preserve missing members below count."""

    if count == 0:
        if not values:
            raise ValueError(f"{subject} must not be empty")
        return list(values.values())
    if count < 1:
        raise ValueError(f"{subject} count must be at least 1")

    indexed: dict[int, object] = {}
    for suffix, value in values.items():
        normalized = suffix.removeprefix(member_prefix)
        if not normalized.isdigit() or int(normalized) < 1:
            raise ValueError(f"{subject} member suffix must be a positive integer, got {suffix!r}")
        index = int(normalized)
        if index <= count:
            if index in indexed:
                raise ValueError(f"{subject} has duplicate member index {index}")
            indexed[index] = value
    if 1 not in indexed:
        raise ValueError(f"{subject} requires member 1")
    return [indexed.get(index) for index in range(1, count + 1)]


def image_array(image: object, *, subject: str = "image") -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 4 or array.shape[0] < 1 or array.shape[3] not in (1, 3, 4):
        raise ValueError(
            f"{subject} must have BHWC shape with 1, 3, or 4 channels, got {array.shape}"
        )
    if array.shape[1] < 1 or array.shape[2] < 1:
        raise ValueError(f"{subject} dimensions must be non-zero, got {array.shape}")
    return np.ascontiguousarray(array)


def mask_array(mask: object, *, subject: str = "mask") -> np.ndarray:
    array = np.asarray(mask, dtype=np.float32)
    if array.ndim != 3 or array.shape[0] < 1 or array.shape[1] < 1 or array.shape[2] < 1:
        raise ValueError(f"{subject} must have non-empty BHW shape, got {array.shape}")
    return np.ascontiguousarray(array)


def normalized_grid(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    x = (np.arange(width, dtype=np.float32) + 0.5) / width
    y = (np.arange(height, dtype=np.float32) + 0.5) / height
    return np.broadcast_to(x[None, :], (height, width)), np.broadcast_to(
        y[:, None], (height, width)
    )


def linear_ramp(width: int, height: int, angle: float) -> np.ndarray:
    if not math.isfinite(angle):
        raise ValueError("angle must be finite")
    x, y = normalized_grid(width, height)
    radians = math.radians(angle)
    dx, dy = math.cos(radians), math.sin(radians)
    projection = (x - 0.5) * dx + (y - 0.5) * dy
    corners = np.array(
        [
            (-0.5 * dx) + (-0.5 * dy),
            (0.5 * dx) + (-0.5 * dy),
            (-0.5 * dx) + (0.5 * dy),
            (0.5 * dx) + (0.5 * dy),
        ],
        dtype=np.float32,
    )
    low, high = float(corners.min()), float(corners.max())
    if high == low:
        return np.zeros((height, width), dtype=np.float32)
    return np.asarray((projection - low) / (high - low), dtype=np.float32)


def radial_ramp(
    width: int, height: int, center_x: float, center_y: float, radius: float
) -> np.ndarray:
    if not all(math.isfinite(value) for value in (center_x, center_y, radius)) or radius <= 0:
        raise ValueError("gradient center must be finite and radius must be positive")
    x, y = normalized_grid(width, height)
    distance = np.sqrt(np.square(x - center_x) + np.square(y - center_y))
    return np.asarray(np.clip(distance / radius, 0.0, 1.0), dtype=np.float32)


def color_from_int(value: int) -> np.ndarray:
    if type(value) is not int or not 0 <= value <= 0xFFFFFF:
        raise ValueError("integer color must be between 0 and 0xFFFFFF")
    return np.asarray(
        [
            ((value >> 16) & 0xFF) / 255.0,
            ((value >> 8) & 0xFF) / 255.0,
            (value & 0xFF) / 255.0,
            1.0,
        ],
        dtype=np.float32,
    )


def is_non_cpu_tensor(value: object) -> bool:
    """True when a live tensor lives on a non-CPU device (keep eager GPU semantics)."""
    device = getattr(value, "device", None)
    return device is not None and getattr(device, "type", "cpu") != "cpu"


def media_dimensions(value: object, *, is_mask: bool | None = None) -> tuple[int, int, int, bool]:
    """Return ``(batch, height, width, is_mask)`` without materializing recorded edits."""
    if is_edited_image(value):
        shape = cast(Any, value).shape
        return int(shape[0]), int(shape[1]), int(shape[2]), False
    if is_edited_mask(value):
        shape = cast(Any, value).shape
        return int(shape[0]), int(shape[1]), int(shape[2]), True
    shape = tuple(int(dim) for dim in cast(Any, value).shape)
    mask = is_mask if is_mask is not None else len(shape) in (2, 3)
    if mask:
        if len(shape) == 2:
            return 1, shape[0], shape[1], True
        return shape[0], shape[1], shape[2], True
    if len(shape) == 3:
        return 1, shape[0], shape[1], False
    return shape[0], shape[1], shape[2], False


def record_media_edits(
    value: object,
    edits: Sequence[Mapping[str, object]],
    *,
    is_mask: bool | None = None,
) -> EditedMedia:
    """Attach canonical edits onto an EditedMedia or wrap a CPU dense array/tensor."""
    if is_edited_media(value):
        media = cast(EditedMedia, value)
        return append_media_edits(media, edits) if edits else media
    shape = tuple(int(dim) for dim in cast(Any, value).shape)
    mask = is_mask if is_mask is not None else len(shape) in (2, 3)
    if mask:
        return edited_mask_from_array(value, edits=edits)
    return edited_image_from_array(value, edits=edits)


def with_shared(choice: Choice, pool: Mapping[str, Input | Choice]) -> Choice:
    """``choice`` with the pool rows its options name with ``Use`` as its shared rows."""
    named = {row.id for option in choice.options for row in option.rows if isinstance(row, Use)}
    return replace(choice, shared=tuple(row for key, row in pool.items() if key in named))


__all__ = [
    "with_shared",
    "MAX_DIMENSION",
    "check_output_size",
    "color_from_int",
    "combo_input",
    "image_array",
    "indexed_family_values",
    "is_non_cpu_tensor",
    "linear_ramp",
    "mask_array",
    "materialized_inputs",
    "media_dimensions",
    "number_input",
    "parse_color",
    "radial_ramp",
    "record_media_edits",
    "validate_canvas",
]
