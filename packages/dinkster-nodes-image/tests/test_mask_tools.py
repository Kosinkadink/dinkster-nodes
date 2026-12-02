"""Observable mask and placement results, one test per node."""

import numpy as np
from dinkster_api.v1 import Curve, Item, Members, Record
from dinkster_image.mask_tools import AdjustMask, CombineMasks, CreateMask, MaskFromImage, MaskInfo
from dinkster_image.paste import CompositeImages, PasteBack


def test_adjust_mask_grows_feathers_and_cleans_without_changing_source() -> None:
    mask = np.zeros((1, 7, 9), dtype="f")
    mask[:, 2:5, 2:5] = 1
    mask[:, 3, 3] = 0
    mask[:, 0, 8] = 1
    result = AdjustMask.execute(mask=mask, fill_holes=True, remove_specks=2)["mask"]
    expected = np.zeros_like(mask)
    expected[:, 2:5, 2:5] = 1
    np.testing.assert_array_equal(result, expected)
    assert mask[0, 3, 3] == 0 and mask[0, 0, 8] == 1
    grown = AdjustMask.execute(mask=expected, grow=1, left=4)["mask"]
    assert grown[0, 3, 1] == 0.5 and grown[0, 3, 5] == 1
    binary = AdjustMask.execute(mask=grown, threshold=Record("on", {"level": 0.5}))["mask"]
    assert binary[0, 3, 1] == 0 and binary[0, 3, 5] == 1


def test_create_mask_sizes_from_image_and_animates_level() -> None:
    result = CreateMask.execute(
        size=Record("image", {"image": np.zeros((1, 4, 7, 3), dtype="f")}),
        shape=Record("rectangle", {"x": 2, "y": 1, "shape_width": 3, "shape_height": 2}),
        frames=2,
        level=Curve(((0, 0.25), (1, 0.75)), "linear"),
    )["mask"]
    expected = np.zeros((2, 4, 7), dtype="f")
    expected[0, 1:3, 2:5] = 0.25
    expected[1, 1:3, 2:5] = 0.75
    np.testing.assert_array_equal(result, expected)


def test_mask_from_image_selects_colour_and_wrapped_hue() -> None:
    image = np.array([[[[1, 0, 0], [0, 1, 0], [1, 0, 0.1]]]], dtype="f")
    exact = MaskFromImage.execute(
        image=image,
        source=Record(
            "colour",
            {
                "colour": "#ff0000",
                "tolerance": 0,
            },
        ),
    )["mask"]
    np.testing.assert_array_equal(exact, [[[1, 0, 0]]])
    hue = MaskFromImage.execute(
        image=image,
        source=Record(
            "hue range",
            {
                "start": 340,
                "end": 20,
            },
        ),
    )["mask"]
    np.testing.assert_array_equal(hue, [[[1, 0, 1]]])


def test_combine_masks_subtracts_all_inputs_in_order() -> None:
    masks = Members(
        Item(str(i), np.array([[value]], dtype="f"))
        for i, value in enumerate(([0.9, 0.4], [0.2, 0.1], [0.3, 0.8]))
    )
    result = CombineMasks.execute(masks=masks, operation="subtract")["mask"]
    np.testing.assert_allclose(result, [[[0.4, 0]]], atol=1e-7)


def test_mask_info_reports_each_frame_region_and_empty_frame() -> None:
    mask = np.zeros((2, 4, 7), dtype="f")
    mask[0, 1:3, 2:5] = 0.5
    info = MaskInfo.execute(mask=mask)
    assert info["area"] == [6, 0] and info["empty"] == [False, True]
    assert info["region"] == [
        [{"x": 2, "y": 1, "width": 3, "height": 2}],
        [{"x": 0, "y": 0, "width": 0, "height": 0}],
    ]
    np.testing.assert_allclose(info["average"], [3 / 28, 0])


def test_paste_back_resizes_each_crop_to_its_own_region() -> None:
    original = np.zeros((2, 4, 7, 3), dtype="f")
    crop = np.stack([np.ones((2, 2, 3), dtype="f"), np.full((2, 2, 3), 0.5, dtype="f")])
    boxes = [
        [{"x": 1, "y": 1, "width": 3, "height": 2}],
        [{"x": 4, "y": 0, "width": 2, "height": 3}],
    ]
    result = PasteBack.execute(original=original, crop=crop, region=boxes)["image"]
    expected = np.zeros_like(original)
    expected[0, 1:3, 1:4] = 1
    expected[1, :3, 4:6] = 0.5
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(original, np.zeros_like(original))
    steady = PasteBack.execute(original=original, crop=crop, region=boxes[0][0])["image"]
    expected = np.zeros_like(original)
    expected[0, 1:3, 1:4] = 1
    expected[1, 1:3, 1:4] = 0.5
    np.testing.assert_array_equal(steady, expected)


def test_composite_images_uses_corner_margin_mask_and_opacity() -> None:
    background = np.full((1, 4, 7, 3), 0.2, dtype="f")
    result = CompositeImages.execute(
        background=background,
        foreground=np.ones((1, 1, 2, 3), dtype="f"),
        at=Record("corner", {"corner": "bottom right", "margin": 1}),
        mask=np.array([[[1, 0]]], dtype="f"),
        opacity=0.5,
    )["image"]
    expected = background.copy()
    expected[0, 2, 4] = 0.6
    np.testing.assert_allclose(result, expected)
