"""Public core image interfaces and alpha-preserving inversion."""

import numpy as np
import torch
from dinkster_image.ported.image_core import (
    ImageInvert,
)
from dinkster_image.ported.image_transform import ImageStitch


def test_inversion_preserves_alpha_and_source_pixels() -> None:
    source = np.array([[[[0.0, 0.25, 0.75, 0.125], [1.0, 0.5, -0.5, 0.875]]]], dtype=np.float32)
    original = source.copy()
    result = ImageInvert.execute(image=source)["IMAGE"]
    np.testing.assert_array_equal(
        result, np.array([[[[1.0, 0.75, 0.25, 0.125], [0.0, 0.5, 1.5, 0.875]]]], dtype=np.float32)
    )
    np.testing.assert_array_equal(source, original)
    rgb = ImageInvert.execute(image=source[..., :3])["IMAGE"]
    np.testing.assert_array_equal(
        rgb, np.array([[[[1.0, 0.75, 0.25], [0.0, 0.5, 1.5]]]], dtype=np.float32)
    )


def test_stitch_uses_selected_resize_method_only_when_matching_sizes() -> None:
    first = torch.full((1, 2, 4, 3), 0.25)
    second = torch.tensor([0.0, 1.0]).reshape(1, 1, 2, 1).expand(-1, -1, -1, 3)
    arguments = dict(
        image1=first,
        image2=second,
        direction="right",
        spacing_width=0,
        spacing_color="black",
    )
    matched = ImageStitch.execute(**arguments, match_image_size=True, method="nearest-exact")[
        "IMAGE"
    ]
    expected = torch.cat((first, second.repeat_interleave(2, 1).repeat_interleave(2, 2)), dim=2)
    torch.testing.assert_close(matched, expected, atol=0, rtol=0)
    padded = torch.cat((second, torch.zeros_like(second)), dim=1)
    for method in ("nearest-exact", "bicubic", "lanczos"):
        unmatched = ImageStitch.execute(**arguments, match_image_size=False, method=method)["IMAGE"]
        torch.testing.assert_close(unmatched, torch.cat((first, padded), dim=2), atol=0, rtol=0)
