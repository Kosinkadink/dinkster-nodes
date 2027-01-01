"""CPU TripoSplat foreground geometry and ordinary host transport."""

from __future__ import annotations

import pytest
import torch
from dinkster_model_families.models_3d.triposplat import (
    TripoSplatPreprocessImage,
)

from tests.lanczos import lanczos_pixels


@pytest.mark.parametrize("erode_radius", (0, 2))
@pytest.mark.parametrize("mask_size", ((64, 96), (32, 48)))
@pytest.mark.parametrize("mask_count", (1, 2, 4))
def test_primary_colors_repeat_resize_masks_and_preserve_inputs(
    erode_radius: int, mask_size: tuple[int, int], mask_count: int
) -> None:
    # Hand-derived: RGB values 2/-1 clamp to primary colors at the center;
    # a centered rectangular alpha region leaves black corners after square padding.
    # The declared stride rounds size 271 down to 256, independently of input size.
    colors = torch.eye(3)
    image = (colors * 3 - 1)[:, None, None, :].expand(3, 64, 96, 3).clone()
    mask = torch.zeros(mask_count, *mask_size)
    height, width = mask_size
    mask[:, height // 4 : 3 * height // 4, width // 4 : 3 * width // 4] = 1
    mask[1:] *= 128 / 255
    original_image, original_mask = image.clone(), mask.clone()
    result = TripoSplatPreprocessImage.execute(
        image=image.numpy(), mask=mask.numpy(), erode_radius=erode_radius, size=271
    )["image"]
    assert result.shape == (3, 256, 256, 3) and result.dtype == torch.float32
    indices = [0, 0, 0] if mask_count == 1 else [0, 1, min(2, mask_count - 1)]
    matte = original_mask[indices, None]
    if hasattr(torch.ops.aten, "_upsample_lanczos2d_aa"):
        # For a primary color over black the entire active channel is coverage.
        if height == 32:
            matte = torch.nn.functional.interpolate(
                matte, scale_factor=2, mode="bilinear", align_corners=False
            )
        alpha = lanczos_pixels(matte, 256, 384)
        if erode_radius:
            alpha = torch.nn.functional.pad(alpha, (2, 2, 2, 2))
            alpha = alpha.unfold(2, 5, 1).unfold(3, 5, 1).amin((-1, -2))
        # The 192-pixel foreground spans 212 pixels including the outer lobes,
        # or 220 with the ramp. Erosion removes those lobes before 20% padding.
        left, top, right, bottom = {
            (64, 0): (64, 0, 318, 254),
            (64, 2): (76, 12, 306, 242),
            (32, 0): (60, -3, 322, 258),
            (32, 2): (72, 8, 310, 246),
        }[height, erode_radius]
        padded = torch.nn.functional.pad(alpha, (0, 0, 3, 2))
        square = padded[:, :, top + 3 : bottom + 3, left:right].contiguous()
        coverage = lanczos_pixels(square, 256, 256).movedim(1, -1)
        torch.testing.assert_close(result, coverage * colors[:, None, None], rtol=0, atol=0)
    else:
        opacity = matte[:, 0, height // 2, width // 2]
        torch.testing.assert_close(result[:, 128, 128], colors * opacity[:, None], rtol=0, atol=0)
    assert torch.count_nonzero(result[:, 0, 0]) == 0
    assert torch.all((result >= 0) & (result <= 1))
    torch.testing.assert_close(image, original_image, rtol=0, atol=0)
    torch.testing.assert_close(mask, original_mask, rtol=0, atol=0)


def test_empty_mask_reports_foreground_error() -> None:
    # Hand-derived: an all-zero mask has no foreground, regardless of RGB values.
    with pytest.raises(ValueError, match="mask is empty .*no foreground pixels"):
        TripoSplatPreprocessImage.execute(
            image=torch.ones(1, 48, 80, 3),
            mask=torch.zeros(1, 48, 80),
            erode_radius=1,
            size=256,
        )


def test_erosion_removes_a_foreground_strip_narrower_than_the_kernel() -> None:
    # Hand-derived: a 5x5 minimum filter removes a three-row strip. Input and
    # requested size are both 256, so the first resize cannot widen the strip.
    image = torch.ones(1, 256, 256, 3)
    mask = torch.zeros(1, 256, 256)
    mask[:, 100:103, 50:200] = 1
    un_eroded = TripoSplatPreprocessImage.execute(image=image, mask=mask, erode_radius=0, size=256)[
        "image"
    ]
    assert torch.count_nonzero(un_eroded) > 0
    with pytest.raises(ValueError, match="mask is empty .*no foreground pixels"):
        TripoSplatPreprocessImage.execute(image=image, mask=mask, erode_radius=2, size=256)
