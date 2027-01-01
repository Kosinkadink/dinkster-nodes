"""CPU behavior for native image tiles and mask preview."""

from __future__ import annotations

import torch
from dinkster_api.v1 import (
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    TypeExpr,
)
from dinkster_media.image.ported.image_tiles import ImageMergeTileList, SplitImageToTileList


def test_split_and_merge_asymmetric_tiles_preserve_dtype_device_and_pixels() -> None:
    image = torch.arange(5 * 7, dtype=torch.float64).reshape(1, 5, 7, 1)
    tiles = SplitImageToTileList.execute(image=image, tile_width=4, tile_height=3, overlap=1)[
        "IMAGE"
    ]
    assert [tile.shape for tile in tiles] == [(1, 3, 4, 1)] * 4
    assert all(tile.dtype == image.dtype and tile.device == image.device for tile in tiles)
    merged = ImageMergeTileList.execute(image_list=tiles, final_width=7, final_height=5, overlap=1)[
        "IMAGE"
    ]
    assert torch.allclose(merged, image)

    grey = torch.full((1, 3, 4, 1), 0.2)
    rgba = torch.tensor([0.4, 0.6, 0.8, 0.3]).expand(1, 3, 4, 4)
    merged = ImageMergeTileList.execute(
        image_list=[grey, rgba], final_width=8, final_height=3, overlap=0
    )["IMAGE"]
    torch.testing.assert_close(
        merged[:, :, :4], torch.tensor([0.2, 0.2, 0.2, 1.0]).expand(1, 3, 4, 4)
    )
    torch.testing.assert_close(merged[:, :, 4:], rgba)


def test_merge_stops_at_missing_tiles_and_crops_partial_tiles() -> None:
    tile = torch.ones((1, 2, 2, 1), dtype=torch.float32)
    merged = ImageMergeTileList.execute(
        image_list=[tile[:, :1]], final_width=4, final_height=2, overlap=0
    )["IMAGE"]
    assert torch.equal(merged[0, 0, :, 0], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.equal(merged[0, 1, :, 0], torch.zeros(4))


_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)
_STRINGS = TypeExpr.list_of(TypeExpr.concrete(CORE_STRING))
