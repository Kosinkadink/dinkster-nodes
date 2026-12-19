"""Picture and mask preparation shared by the inpainting encoders."""

import importlib
from typing import Any

from .batch_resize import match_batch_counts


def inpaint_pixels_and_mask(pixels: Any, mask: Any, ratio: int) -> tuple[Any, Any]:
    """Return the picture and its mask center-cropped to a multiple of ratio.

    The mask is repeated to the picture count and resized to the picture, and
    comes back as batch, 1, height, width.
    """
    torch = importlib.import_module("torch")
    mask = match_batch_counts([mask], count=len(pixels))[0]
    mask = torch.nn.functional.interpolate(
        mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1])),
        size=(pixels.shape[1], pixels.shape[2]),
        mode="bilinear",
    )
    width = (pixels.shape[1] // ratio) * ratio
    height = (pixels.shape[2] // ratio) * ratio
    if pixels.shape[1] == width and pixels.shape[2] == height:
        return pixels, mask
    x_offset = (pixels.shape[1] % ratio) // 2
    y_offset = (pixels.shape[2] % ratio) // 2
    return (
        pixels[:, x_offset : width + x_offset, y_offset : height + y_offset, :],
        mask[:, :, x_offset : width + x_offset, y_offset : height + y_offset],
    )


def gray_masked_pixels(pixels: Any, mask: Any) -> Any:
    """Return a copy of the picture with its masked area set to middle gray."""
    result = pixels.clone()
    inverse_mask = (1.0 - mask.round()).squeeze(1)
    for channel in range(3):
        result[:, :, :, channel] -= 0.5
        result[:, :, :, channel] *= inverse_mask
        result[:, :, :, channel] += 0.5
    return result
