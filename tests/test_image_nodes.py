from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from dinkster_api.v1 import (
    DETECTION_TYPE,
    REGION_TYPE,
    SEGMENTATION_TYPE,
    VECTOR_TYPE,
    Region,
    TypeRegistry,
)
from dinkster_image.geometry import (
    ImageCrop,
    MakeRegion,
    RegionInfo,
)
from dinkster_image.types import RESERVED_TYPE_IDS, register_image_types

GOLDEN_PATH = Path(__file__).parent / "goldens" / "image_geometry_e20d433a.json"
GOLDEN = cast("dict[str, object]", json.loads(GOLDEN_PATH.read_text(encoding="utf-8")))
GOLDEN_CASES = cast("dict[str, object]", GOLDEN["cases"])


def _image(height: int = 3, width: int = 4, batch: int = 1, channels: int = 3) -> np.ndarray:
    values = np.arange(batch * height * width * channels, dtype=np.float32)
    return values.reshape(batch, height, width, channels) / max(1, values.size - 1)


def _golden_array(name: str) -> np.ndarray:
    record = cast("dict[str, object]", GOLDEN_CASES[name])
    shape = cast("list[int]", record["shape"])
    values = cast("list[float]", record["values"])
    return np.asarray(values, dtype=np.float32).reshape(shape)


def _golden_source() -> np.ndarray:
    record = cast("dict[str, object]", GOLDEN["source"])
    return np.asarray(cast("list[float]", record["values"]), dtype=np.float32).reshape(
        cast("list[int]", record["shape"])
    )


def test_comfy_geometry_golden_has_the_required_pin_and_cases() -> None:
    assert GOLDEN["baseline"] == "e20d433a4966dcc88fa5abbae6ace824cb78b263"
    assert set(GOLDEN_CASES) == {
        "AdjustBrightness",
        "AdjustContrast",
        "GetImageSize",
        "ImageBlend:difference",
        "ImageBlend:multiply",
        "ImageBlend:normal",
        "ImageBlend:overlay",
        "ImageBlend:screen",
        "ImageBlend:soft_light",
        "ImageBlur",
        "ImageBlur:stress",
        "ImageCompositeMasked",
        "ImageCompositeMasked:resize-source",
        "ImageCrop",
        "ImageCrop:clamped-origin",
        "ImageCropV2",
        "ImageFlip:x-axis: vertically",
        "ImageFlip:y-axis: horizontally",
        "ImagePadForOutpaint:image",
        "ImagePadForOutpaint:mask",
        "ImageQuantize:bayer-16",
        "ImageQuantize:bayer-2",
        "ImageQuantize:bayer-4",
        "ImageQuantize:bayer-8",
        "ImageQuantize:floyd-steinberg",
        "ImageQuantize:none",
        "ImageRGBToYUV:U",
        "ImageRGBToYUV:V",
        "ImageRGBToYUV:Y",
        "ImageRotate:180 degrees",
        "ImageRotate:270 degrees",
        "ImageRotate:90 degrees",
        "ImageRotate:none",
        "ImageScale:area",
        "ImageScale:bilinear-downscale",
        "ImageScale:bilinear-center",
        "ImageScale:bicubic-nonlinear",
        "ImageScale:bicubic-nonlinear-source",
        "ImageScale:lanczos",
        "ImageScale:nearest-exact",
        "ImageScale:nearest-exact-center-odd",
        "ImageScaleBy",
        "ImageScaleBy:bicubic-nonlinear",
        "ImageScaleToMaxDimension",
        "ImageScaleToMaxDimension:bicubic-nonlinear",
        "ImageScaleToTotalPixels",
        "ImageScaleToTotalPixels:bicubic-nonlinear",
        "ImageSharpen",
        "ImageSharpen:stress",
        "ImageFilter:stress-source",
        "ImageInvert",
        "ImageYUVToRGB",
        "JoinImageWithAlpha",
        "NormalizeImages",
        "Morphology:bottom_hat",
        "Morphology:close",
        "Morphology:dilate",
        "Morphology:erode",
        "Morphology:gradient",
        "Morphology:open",
        "Morphology:source",
        "Morphology:top_hat",
        "PorterDuffImageComposite:image",
        "PorterDuffImageComposite:mask",
        "PorterDuffImageComposite:aspect-destination",
        "PorterDuffImageComposite:aspect-destination-mask",
        "PorterDuffImageComposite:aspect-image",
        "PorterDuffImageComposite:aspect-mask",
        "PorterDuffImageComposite:aspect-source",
        "PorterDuffImageComposite:aspect-source-mask",
        "PrimitiveBoundingBox",
        "SplitImageWithAlpha:image",
        "SplitImageWithAlpha:mask",
    }


def test_core_region_and_crop_match_comfy_goldens() -> None:
    source = _golden_source()
    made_region = cast("Region", MakeRegion.execute(x=1, y=2, width=3, height=4)["region"])
    assert made_region.to_record() == GOLDEN_CASES["PrimitiveBoundingBox"]

    crop = ImageCrop.execute(
        image=source,
        x=1,
        y=1,
        width=2,
        height=2,
        rounding="floor",
    )
    crop_v2 = ImageCrop.execute(
        image=source,
        region=Region(1, 0, 3, 2),
        rounding="floor",
    )
    np.testing.assert_array_equal(crop["image"], _golden_array("ImageCrop"))
    np.testing.assert_array_equal(crop_v2["image"], _golden_array("ImageCropV2"))


def test_region_is_frozen_validated_and_has_deterministic_codec() -> None:
    region = Region(x=1, y=2.5, width=3, height=4)
    assert region.right == 4
    assert region.bottom == 6.5
    assert region.to_record() == {"x": 1, "y": 2.5, "width": 3, "height": 4}
    with pytest.raises(FrozenInstanceError):
        region.x = 2  # type: ignore[misc]

    registry = TypeRegistry()
    register_image_types(registry)
    register_image_types(registry)
    spec = registry.spec(REGION_TYPE)
    assert spec.encode(region) == b'{"height":4,"width":3,"x":1,"y":2.5}'
    assert spec.decode(spec.encode(region)) == region
    assert spec.coerce is not None
    assert spec.coerce({"x": 1, "y": 2.5, "width": 3, "height": 4}) == region
    assert spec.meta is not None
    assert spec.meta(region) == region.to_record()


def test_region_info_preserves_the_region_and_exposes_coordinates() -> None:
    region = Region(x=1, y=2.5, width=3, height=4)
    assert RegionInfo.execute(region=region) == {
        "region": region,
        "x": 1.0,
        "y": 2.5,
        "width": 3.0,
        "height": 4.0,
        "integer_x": 1,
        "integer_y": 2,
        "integer_width": 3,
        "integer_height": 5,
    }
    assert RegionInfo.execute(region=region, integer_rounding="round")["integer_height"] == 4


@pytest.mark.parametrize(
    ("values", "error"),
    [
        ((True, 0, 1, 1), TypeError),
        ((math.inf, 0, 1, 1), ValueError),
        ((0, 0, -1, 1), ValueError),
    ],
)
def test_region_rejects_invalid_coordinates(
    values: tuple[object, object, object, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        Region(*values)  # type: ignore[arg-type]


def test_region_codec_rejects_invalid_records() -> None:
    registry = TypeRegistry()
    register_image_types(registry)
    spec = registry.spec(REGION_TYPE)
    assert spec.coerce is not None
    with pytest.raises(TypeError, match="expects an object"):
        spec.coerce([])
    with pytest.raises(ValueError, match="requires exactly"):
        spec.coerce({"x": 1, "y": 2, "width": 3})
    with pytest.raises(ValueError, match="invalid REGION payload"):
        spec.decode(b"not json")


def test_future_spatial_type_names_are_reserved() -> None:
    assert VECTOR_TYPE == "VECTOR"
    assert SEGMENTATION_TYPE == "SEGMENTATION"
    assert DETECTION_TYPE == "DETECTION"
    assert RESERVED_TYPE_IDS == {VECTOR_TYPE, SEGMENTATION_TYPE}


def test_make_region_returns_the_shared_value() -> None:
    assert MakeRegion.execute(x=1, y=2, width=3, height=4) == {"region": Region(1, 2, 3, 4)}


def test_crop_clips_or_pads_fractional_regions_with_explicit_rounding() -> None:
    image = _image(height=3, width=4, channels=1)
    clipped = ImageCrop.execute(
        image=image,
        region=Region(-0.2, 0.8, 3.1, 3),
        rounding="expand",
        outside="clip",
    )
    padded = ImageCrop.execute(
        image=image,
        region=Region(-1, -1, 3, 3),
        outside="pad",
        fill=0.25,
    )
    assert clipped["region"] == Region(0, 0, 3, 3)
    np.testing.assert_array_equal(clipped["image"], image[:, :, :3, :])
    assert padded["region"] == Region(-1, -1, 3, 3)
    assert np.asarray(padded["image"]).shape == (1, 3, 3, 1)
    np.testing.assert_array_equal(np.asarray(padded["image"])[:, 0, :, :], 0.25)
    np.testing.assert_array_equal(np.asarray(padded["image"])[:, :, 0, :], 0.25)


def test_crop_comfy_policy_clamps_the_origin_before_slicing() -> None:
    result = ImageCrop.execute(
        image=_golden_source(),
        x=20,
        y=20,
        width=2,
        height=2,
        rounding="floor",
        outside="comfy",
    )
    np.testing.assert_array_equal(result["image"], _golden_array("ImageCrop:clamped-origin"))
    assert result["region"] == Region(3, 2, 2, 2)


def test_crop_region_overrides_coordinates_and_zero_size_extends_to_edge() -> None:
    image = _image(channels=1)
    from_region = ImageCrop.execute(
        image=image,
        region=Region(1, 1, 2, 1),
        x=0,
        y=0,
        width=4,
        height=3,
    )
    to_edge = ImageCrop.execute(image=image, x=1, y=1, width=0, height=0)
    np.testing.assert_array_equal(from_region["image"], image[:, 1:2, 1:3, :])
    np.testing.assert_array_equal(to_edge["image"], image[:, 1:, 1:, :])


def test_crop_placement_applies_offsets_and_reports_the_clipped_region() -> None:
    image = _image(height=5, width=7, channels=1)
    result = ImageCrop.execute(
        image=image,
        placement="bottom_right",
        width=4,
        height=3,
        x=-1,
        y=1,
        rounding="floor",
    )
    assert result["region"] == Region(2, 3, 4, 2)
    np.testing.assert_array_equal(result["image"], image[:, 3:5, 2:6, :])


def test_crop_derives_union_region_from_mask_and_returns_synchronized_mask() -> None:
    image = _image(height=4, width=5, batch=2, channels=1)
    mask = np.zeros((1, 4, 5), dtype=np.float32)
    mask[:, 1:3, 2:5] = 0.75
    result = ImageCrop.execute(
        image=image,
        mask=mask,
        mask_threshold=0.5,
        padding=1,
    )
    assert result["region"] == Region(1, 0, 4, 4)
    np.testing.assert_array_equal(result["image"], image[:, :, 1:5, :])
    expected_mask = np.broadcast_to(mask[:, :, 1:5], (2, 4, 4))
    np.testing.assert_array_equal(result["mask"], expected_mask)


def test_crop_mask_blur_uses_essentials_kernel_size_semantics() -> None:
    image = _image(height=5, width=5, channels=1)
    mask = np.zeros((1, 5, 5), dtype=np.float32)
    mask[:, 2, 2] = 1.0
    result = ImageCrop.execute(image=image, mask=mask, mask_blur=3)
    assert result["region"] == Region(1, 1, 3, 3)
    assert np.asarray(result["image"]).shape == (1, 3, 3, 1)
    assert np.asarray(result["mask"]).shape == (1, 3, 3)
    assert np.all(np.asarray(result["mask"]) > 0)


def test_crop_rejects_empty_or_mismatched_masks_and_disjoint_regions() -> None:
    image = _image()
    with pytest.raises(ValueError, match="selected pixels"):
        ImageCrop.execute(image=image, mask=np.zeros((1, 3, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="dimensions must match"):
        ImageCrop.execute(image=image, mask=np.zeros((1, 2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="does not intersect"):
        ImageCrop.execute(image=image, region=Region(10, 10, 2, 2))
