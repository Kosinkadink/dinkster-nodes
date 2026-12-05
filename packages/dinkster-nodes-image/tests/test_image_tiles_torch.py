"""CPU behavior for native image tiles and mask preview."""

from __future__ import annotations

from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    TypeExpr,
)
from dinkster_image.ported.image_tiles import ImageMergeTileList, SplitImageToTileList
from dinkster_image.ported.mask_preview import MaskPreview
from dinkster_schema import use_reporter
from dinkster_utilities.utilities import PreviewAny
from dinkster_values import TypeRegistry, register_core_types
from dinkster_values.model import PyObjPayload
from PIL import Image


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


def test_merge_stops_at_missing_tiles_and_crops_partial_tiles() -> None:
    tile = torch.ones((1, 2, 2, 1), dtype=torch.float32)
    merged = ImageMergeTileList.execute(
        image_list=[tile[:, :1]], final_width=4, final_height=2, overlap=0
    )["IMAGE"]
    assert torch.equal(merged[0, 0, :, 0], torch.tensor([1.0, 1.0, 0.0, 0.0]))
    assert torch.equal(merged[0, 1, :, 0], torch.zeros(4))


def test_mask_preview_passes_through_mask_and_reports_png() -> None:
    mask = torch.tensor([[[0.0, 1.0], [0.5, 0.25]]])
    reports: list[tuple[str, dict[str, object], bytes | None]] = []
    with use_reporter(lambda name, data, blob: reports.append((name, dict(data), blob))):
        result = MaskPreview.execute(mask=mask)["mask"]
    assert result is mask
    assert reports[0][:2] == ("preview", {"mime": "image/png", "width": 2, "height": 2})
    assert reports[0][2] is not None and reports[0][2].startswith(b"\x89PNG\r\n\x1a\n")
    with use_reporter(lambda name, data, blob: reports.append((name, dict(data), blob))):
        assert MaskPreview.execute(mask=mask, image=torch.zeros((1, 2, 2, 3)))["mask"] is mask
    overlay = np.asarray(Image.open(BytesIO(reports[-1][2])))
    np.testing.assert_allclose(overlay[..., 0], [[0, 128], [64, 32]], atol=1)
    assert not overlay[..., 1:3].any()


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (None, "None"),
        (False, "False"),
        ("first\nsecond", "first\nsecond"),
        ({"n": [2, 7]}, '{\n    "n": [\n        2,\n        7\n    ]\n}'),
    ],
)
def test_preview_any_returns_and_reports_the_formatted_value(source: object, expected: str) -> None:
    registry = TypeRegistry()
    register_core_types(registry)
    envelope = replace(registry.wrap("STRING", ""), payload=PyObjPayload(source))
    reports: list[dict[str, object]] = []
    with use_reporter(lambda _name, data, _blob: reports.append(dict(data))):
        result = PreviewAny.execute(input_values={"source": envelope})
        assert result["STRING"] == expected
        assert result["source"] is envelope
    assert reports == [{"step": 1, "total": 1, "text": expected}]


def test_preview_any_formats_tensor_edges_and_unserializable_objects() -> None:
    registry = TypeRegistry()
    register_core_types(registry)
    donor = registry.wrap("STRING", "")
    tensor = torch.arange(50)
    envelope = replace(donor, payload=PyObjPayload(tensor))
    expected = "tensor([ 0,  1,  2,  3,  4,  5,  ..., 44, 45, 46, 47, 48, 49])"
    torch.set_printoptions(threshold=20)
    try:
        result = PreviewAny.execute(input_values={"source": envelope})
        assert result["STRING"] == expected
        assert result["source"] is envelope
    finally:
        torch.set_printoptions(profile="default")

    class BrokenString:
        def __str__(self) -> str:
            raise ValueError("cannot stringify")

    source = BrokenString()
    envelope = replace(donor, payload=PyObjPayload(source))
    result = PreviewAny.execute(input_values={"source": envelope})
    assert result["STRING"] == "source exists, but could not be serialized."
    assert result["source"] is envelope


_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)
_STRINGS = TypeExpr.list_of(TypeExpr.concrete(CORE_STRING))
