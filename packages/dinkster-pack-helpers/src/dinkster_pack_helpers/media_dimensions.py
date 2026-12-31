"""Shape inspection for images and masks."""

from typing import Any, cast

from dinkster_api.v1 import is_edited_image, is_edited_mask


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
