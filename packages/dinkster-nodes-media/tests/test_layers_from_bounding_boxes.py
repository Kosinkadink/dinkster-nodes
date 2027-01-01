"""Per-frame placement, cropping and inherited canvas behavior."""

import copy
from typing import Any

import numpy as np
import pytest
from dinkster_api.v1 import Record, Region, RegionItem, Regions
from dinkster_media.image.layers_from_bounding_boxes import LayersFromBoundingBoxes


def test_layer_frames_crop_content_preserve_mask_and_append_without_mutation():
    image = np.arange(3 * 5 * 7 * 3).reshape(3, 5, 7, 3)
    mask = np.arange(35).reshape(1, 5, 7)
    previous = {"version": 1, "canvas": [320, 180], "layers": [{"z_index": 7}]}
    before = copy.deepcopy(previous)
    result: Any = LayersFromBoundingBoxes.execute(
        image=image,
        mask=mask,
        layers=previous,
        bboxes=[
            {
                "x": 13,
                "y": 29,
                "width": 100,
                "height": 80,
                "metadata": {"content_rect": [2, 1, 3, 2], "name": "Crop", "z_index": 4},
            },
            {"x": 61, "y": 17, "width": 33, "height": 19, "metadata": {"desc": "Scaled"}},
        ],
    )["LAYERS"]
    assert result["canvas"] == (320, 180)
    assert previous == before
    cropped, scaled, missing = result["layers"][1:]
    assert {key: value for key, value in cropped.items() if key not in ("image", "mask")} == {
        "type": "raster",
        "x": 15,
        "y": 30,
        "z_index": 4,
        "name": "Crop",
    }
    np.testing.assert_array_equal(cropped["image"], image[:1, 1:3, 2:5])
    np.testing.assert_array_equal(cropped["mask"], mask[:, 1:3, 2:5])
    assert {key: value for key, value in scaled.items() if key not in ("image", "mask")} == {
        "type": "raster",
        "x": 61,
        "y": 17,
        "z_index": 9,
        "w": 33,
        "h": 19,
        "name": "Scaled",
    }
    np.testing.assert_array_equal(scaled["image"], image[1:2])
    np.testing.assert_array_equal(missing["image"], image[2:3])
    np.testing.assert_array_equal(missing["mask"], mask)
    assert (missing["x"], missing["y"], missing["z_index"]) == (0, 0, 10)


def test_layer_normalized_elements_need_canvas_and_resolve_asymmetric_dimensions():
    image = np.zeros((1, 3, 5, 3))
    element = {"bbox": [100, 250, 800, 750], "desc": "Element"}
    with pytest.raises(ValueError, match="normalized element boxes need canvas_width"):
        LayersFromBoundingBoxes.execute(image=image, bboxes=[element])
    document: Any = LayersFromBoundingBoxes.execute(
        image=image, bboxes=[element], canvas_width=400, canvas_height=200
    )["LAYERS"]
    assert document["canvas"] == (400, 200)
    layer = document["layers"][0]
    assert (layer["x"], layer["y"], layer["w"], layer["h"], layer["name"]) == (
        100,
        20,
        200,
        140,
        "Element",
    )


def test_content_rectangle_crops_after_fitting_the_full_mask_to_the_picture():
    image = np.arange(105, dtype=np.float32).reshape(1, 5, 7, 3) / 104
    mask = np.arange(140, dtype=np.float32).reshape(1, 10, 14) / 139
    result: Any = LayersFromBoundingBoxes.execute(
        image=image,
        mask=mask,
        bboxes={
            "x": 8,
            "y": 9,
            "width": 3,
            "height": 2,
            "metadata": {"content_rect": [2, 1, 3, 2]},
        },
    )["LAYERS"]
    layer = result["layers"][0]
    np.testing.assert_allclose(
        layer["mask"], np.array([[[39.5, 41.5, 43.5], [67.5, 69.5, 71.5]]], dtype=np.float32) / 139
    )
    np.testing.assert_array_equal(layer["image"], image[:, 1:3, 2:5])
    assert (layer["x"], layer["y"]) == (10, 10)

    for height, width in ((1, 1), (2, 2), (2, 7), (5, 3)):
        fitted = LayersFromBoundingBoxes.execute(
            image=image,
            mask=np.full((1, height, width), 0.6, dtype=np.float32),
            bboxes={
                "x": 8,
                "y": 9,
                "width": 3,
                "height": 2,
                "metadata": {"content_rect": [3, 2, 3, 2]},
            },
        )["LAYERS"]["layers"][0]
        np.testing.assert_allclose(fitted["mask"], np.full((1, 2, 3), 0.6))
        np.testing.assert_array_equal(fitted["image"], image[:, 2:4, 3:6])
    partial = LayersFromBoundingBoxes.execute(
        image=image,
        mask=np.arange(12, dtype=np.float32).reshape(1, 3, 4) / 20,
        if_sizes_differ=Record(
            "resize to the first", {"method": "nearest-exact", "fit": "stretch"}
        ),
        bboxes={
            "x": 8,
            "y": 9,
            "width": 3,
            "height": 2,
            "metadata": {"content_rect": [3, 2, 3, 2]},
        },
    )["LAYERS"]["layers"][0]
    np.testing.assert_allclose(
        partial["mask"], np.array([[[6, 6, 7], [10, 10, 11]]], dtype=np.float32) / 20
    )
    np.testing.assert_array_equal(partial["image"], image[:, 2:4, 3:6])
    assert (partial["x"], partial["y"]) == (11, 11)

    pattern = np.array([[[0, 0.2], [0.6, 0.8]]], dtype=np.float32)
    box = {
        "x": 8,
        "y": 9,
        "width": 4,
        "height": 3,
        "metadata": {"content_rect": [2, 1, 4, 3]},
    }
    for target in ("first", "largest", "smallest"):
        patterned = LayersFromBoundingBoxes.execute(
            image=image,
            mask=pattern,
            bboxes=box,
            if_sizes_differ=Record(
                f"resize to the {target}", {"method": "nearest-exact", "fit": "stretch"}
            ),
        )["LAYERS"]["layers"][0]
        np.testing.assert_allclose(
            patterned["mask"],
            [[[0, 0.2, 0.2, 0.2], [0.6, 0.8, 0.8, 0.8], [0.6, 0.8, 0.8, 0.8]]],
        )
        np.testing.assert_array_equal(patterned["image"], image[:, 1:4, 2:6])
    with pytest.raises(ValueError, match="masks differ in size: 7 x 5 and 2 x 2"):
        LayersFromBoundingBoxes.execute(
            image=image, mask=pattern, bboxes=box, if_sizes_differ=Record("stop", {})
        )
    np.testing.assert_array_equal(image, np.arange(105, dtype=np.float32).reshape(1, 5, 7, 3) / 104)
    np.testing.assert_array_equal(pattern, np.array([[[0, 0.2], [0.6, 0.8]]], dtype=np.float32))
    for offset in (16, 56, 80):
        empty = LayersFromBoundingBoxes.execute(
            image=np.full((1, 128, 128, 3), 0.25, dtype=np.float32),
            mask=np.zeros((1, 64, 64), dtype=np.float32),
            bboxes={
                "x": 0,
                "y": 0,
                "width": 16,
                "height": 16,
                "metadata": {"content_rect": [offset, offset, 16, 16]},
            },
        )["LAYERS"]["layers"][0]
        np.testing.assert_array_equal(empty["mask"], np.zeros((1, 16, 16)))
        np.testing.assert_array_equal(empty["image"], np.full((1, 16, 16, 3), 0.25))
        assert (empty["x"], empty["y"]) == (offset, offset)


def test_layer_crop_disabled_preserves_scaling_and_repeats_last_short_mask():
    image = np.arange(3 * 4 * 6 * 3).reshape(3, 4, 6, 3)
    mask = np.arange(2 * 4 * 6).reshape(2, 4, 6)
    result: Any = LayersFromBoundingBoxes.execute(
        image=image,
        mask=mask,
        crop_to_content=False,
        bboxes={
            "x": 8,
            "y": 9,
            "width": 15,
            "height": 17,
            "metadata": {"content_rect": [1, 2, 2, 1]},
        },
    )["LAYERS"]
    layers = result["layers"]
    np.testing.assert_array_equal(layers[0]["image"], image[:1])
    assert (layers[0]["x"], layers[0]["y"], layers[0]["w"], layers[0]["h"]) == (8, 9, 15, 17)
    np.testing.assert_array_equal(layers[1]["mask"], mask[1:2])
    np.testing.assert_array_equal(layers[2]["mask"], mask[1:2])


def test_region_frames_follow_the_count_policy_without_changing_picture_pairing():
    image = np.arange(3 * 5 * 7 * 3, dtype=np.float32).reshape(3, 5, 7, 3) / 315
    mask = np.arange(3 * 5 * 7, dtype=np.float32).reshape(3, 5, 7) / 105
    frames = tuple(
        (RegionItem(Region(index + 1, index, 2, 3), f"guide-{index}"),) for index in range(4)
    )
    for count, policy, selected in (
        (2, "repeat the last", [0, 1, 1]),
        (2, "cycle", [0, 1, 0]),
        (2, "stop at the shorter", [0, 1]),
        (4, "repeat the last", [0, 1, 2]),
        (1, "repeat the last", [0, 0, 0]),
        (3, "repeat the last", [0, 1, 2]),
    ):
        layers: Any = LayersFromBoundingBoxes.execute(
            image=image,
            mask=mask,
            bboxes=Regions(frames[:count], (5, 7)),
            if_counts_differ=policy,
        )["LAYERS"]["layers"]
        assert [(layer["x"], layer["y"], layer["name"]) for layer in layers] == [
            (index + 1, index, f"guide-{index}") for index in selected
        ]
        for frame_index, layer in enumerate(layers):
            np.testing.assert_array_equal(layer["image"], image[frame_index : frame_index + 1])
            np.testing.assert_array_equal(layer["mask"], mask[frame_index : frame_index + 1])
    assert (
        LayersFromBoundingBoxes.execute(image=image, bboxes=Regions((), (5, 7)))["LAYERS"]["layers"]
        == []
    )
