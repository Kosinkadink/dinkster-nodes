"""Image filter schemas and CPU behavior match the fixed ComfyUI reference."""

from __future__ import annotations

import numpy as np
from dinkster_media.image.ported.image_filters import (
    ImageBlur,
    ImageSharpen,
)


def test_zero_radius_returns_original_live_value() -> None:
    image = np.arange(12, dtype=np.float32).reshape(1, 2, 2, 3)
    assert ImageBlur.execute(image=image, blur_radius=0, sigma=1.0)["IMAGE"] is image
    assert (
        ImageSharpen.execute(image=image, sharpen_radius=0, sigma=1.0, alpha=1.0)["IMAGE"] is image
    )
