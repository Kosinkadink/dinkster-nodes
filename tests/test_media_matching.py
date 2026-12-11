"""Shared matching preserves frame identity, image planes and mask coverage."""

import pytest
import torch
import torch.nn.functional as F
from dinkster_api.v1 import Item, Members, Record, Region, RegionItem, Regions
from dinkster_image.layers_from_bounding_boxes import LayersFromBoundingBoxes
from dinkster_image.media_batch import Batch
from dinkster_image.media_lists import ListToBatch
from dinkster_image.ported.image_layers import AddLayer
from dinkster_pack_helpers.batch_resize import (
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
    resize_spatial,
)


def test_count_matching_repeats_last_without_cycling_or_losing_longer_frames() -> None:
    short = torch.tensor([2, 7]).reshape(2, 1, 1)
    long = torch.tensor([11, 13, 17, 19, 23]).reshape(5, 1, 1)
    for batches in ([short, long], [long, short]):
        for policy, expected_short, expected_long in (
            ("repeat the last", [2, 7, 7, 7, 7], [11, 13, 17, 19, 23]),
            ("cycle", [2, 7, 2, 7, 2], [11, 13, 17, 19, 23]),
            ("stop at the shorter", [2, 7], [11, 13]),
        ):
            output = match_batch_counts(batches, policy)
            expected = [expected_short, expected_long]
            if batches[0] is long:
                expected.reverse()
            assert [batch.flatten().tolist() for batch in output] == expected
    assert match_batch_counts([short, long])[0].flatten().tolist() == [2, 7, 7, 7, 7]
    assert [batch.flatten().tolist() for batch in match_batch_counts([short, long], count=3)] == [
        [2, 7, 7],
        [11, 13, 17],
    ]
    empty, truncated = match_batch_counts([short[:0], long], "stop at the shorter")
    assert empty.tolist() == truncated.tolist() == []
    with pytest.raises(ValueError, match="empty batch"):
        match_batch_counts([short[:0], long])


def test_sizes_crop_before_filtering_and_keep_mask_and_picture_filters_distinct() -> None:
    first = torch.arange(3 * 5 * 3, dtype=torch.float32).reshape(1, 3, 5, 3) / 45
    pattern = torch.tensor(
        [
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
        ]
    ).unsqueeze(0)
    picture = torch.stack((pattern, 1 - pattern, pattern / 2), dim=-1)
    retained, mask, image = match_media_sizes([first, pattern, picture])
    torch.testing.assert_close(retained, first)
    # The ideal 8 1/3-wide crop rounds to one removed column on each side.
    cropped = pattern[..., 1:10].unsqueeze(1)
    expected_mask = F.interpolate(cropped, (3, 5), mode="bilinear", antialias=True)
    expected_image = F.interpolate(
        picture[:, :, 1:10].movedim(-1, 1), (3, 5), mode="bicubic", antialias=True
    ).movedim(1, -1)
    torch.testing.assert_close(mask, expected_mask.squeeze(1))
    torch.testing.assert_close(image, expected_image)
    assert not torch.allclose(mask, image[..., 0])
    for antialias in (False, True):
        policy = Record(
            "resize to the first", {"method": "bilinear", "fit": "stretch", "antialias": antialias}
        )
        actual = resize_spatial(pattern, (3, 5), policy, mask=True)
        expected = F.interpolate(pattern.unsqueeze(1), (3, 5), mode="bilinear", antialias=antialias)
        torch.testing.assert_close(actual, expected.squeeze(1))
    with pytest.raises(ValueError, match="differ in size"):
        match_media_sizes([first, pattern], Record("stop", {}))
    for size in ((1, 100), (100, 1)):
        # A center crop must retain pixels even when rounding would remove both halves.
        actual = resize_spatial(torch.full((1, 4, 4), 0.75), size)
        torch.testing.assert_close(actual, torch.full((1, *size), 0.75))


def test_missing_alpha_is_solid_and_existing_alpha_is_unchanged() -> None:
    rgb = torch.tensor([[[[0.2, 0.7, 0.4], [0.9, 0.1, 0.6]]]])
    rgba = torch.tensor([[[[0.8, 0.3, 0.1, 0.25], [0.4, 0.6, 0.2, 0.75]]]])
    for inputs in ([rgb, rgba], [rgba, rgb]):
        outputs = match_image_channels(inputs, kind="join", node="Batch")
        for original, output in zip(inputs, outputs, strict=True):
            if original.shape[-1] == 3:
                torch.testing.assert_close(output[..., :3], rgb)
                torch.testing.assert_close(output[..., 3], torch.ones((1, 1, 2)))
            else:
                torch.testing.assert_close(output, rgba)
    torch.testing.assert_close(match_image_channels([rgb], kind="join", node="Batch")[0], rgb)
    grey_alpha = torch.tensor([[[[0.3, 0.2], [0.8, 0.6]]]])
    grey_rgba = torch.tensor([[[[0.3, 0.3, 0.3, 0.2], [0.8, 0.8, 0.8, 0.6]]]])
    for numpy in (False, True):
        inputs = [grey_alpha.numpy(), rgb.numpy()] if numpy else [grey_alpha, rgb]
        joined = match_image_channels(inputs, kind="join", node="Batch")
        torch.testing.assert_close(torch.as_tensor(joined[0]), grey_rgba)
        torch.testing.assert_close(torch.as_tensor(joined[1])[..., 3], torch.ones((1, 1, 2)))
        color = match_image_channels(inputs, kind="color", node="Color operation")
        torch.testing.assert_close(torch.as_tensor(color[0]), grey_rgba[..., :3])
        torch.testing.assert_close(torch.as_tensor(color[1]), rgb)
        alpha = match_image_channels(inputs, kind="alpha", node="Composite")
        torch.testing.assert_close(torch.as_tensor(alpha[0]), grey_rgba)
    for inputs in ([grey_alpha[..., :1], grey_alpha], [grey_alpha, grey_alpha[..., :1]]):
        joined = match_image_channels(inputs, kind="join", node="Batch")
        for original, output in zip(inputs, joined, strict=True):
            torch.testing.assert_close(output[..., :1], original[..., :1])
            expected_alpha = original[..., 1] if original.shape[-1] == 2 else torch.ones((1, 1, 2))
            torch.testing.assert_close(output[..., 1], expected_alpha)
    with pytest.raises(ValueError, match="Batch takes grey"):
        match_image_channels([torch.zeros(1, 2, 3, 5)], kind="join", node="Batch")


def test_picture_batches_promote_grey_without_turning_alpha_into_color() -> None:
    grey = torch.tensor([[[[0.2, 0.7], [0.8, 0.3]]]])
    rgb = torch.tensor([[[[0.1, 0.4, 0.9], [0.5, 0.6, 0.2]]]])
    expected = torch.tensor(
        [
            [[[0.2, 0.2, 0.2, 0.7], [0.8, 0.8, 0.8, 0.3]]],
            [[[0.1, 0.4, 0.9, 1.0], [0.5, 0.6, 0.2, 1.0]]],
        ]
    )
    for node in (Batch, ListToBatch):
        for values in ([grey, rgb], [rgb, grey]):
            inputs = (
                {"list": values}
                if node is ListToBatch
                else {
                    "items": Members(Item(str(index), value) for index, value in enumerate(values))
                }
            )
            actual = node.execute(**inputs)["batch"]
            torch.testing.assert_close(actual, expected if values[0] is grey else expected.flip(0))


def test_layer_builders_match_masks_without_changing_placement_or_frame_identity() -> None:
    pictures = torch.tensor([0.2, 0.5, 0.9])[:, None, None, None].expand(3, 3, 5, 1)
    masks = torch.tensor([0.1, 0.8])[:, None, None].expand(2, 7, 11)
    regions = Regions(tuple((RegionItem(Region(index * 7, 2, 5, 3)),) for index in range(3)))
    for policy, levels in (
        ("repeat the last", [0.1, 0.8, 0.8]),
        ("cycle", [0.1, 0.8, 0.1]),
        ("stop at the shorter", [0.1, 0.8]),
    ):
        for node in (AddLayer, LayersFromBoundingBoxes):
            extra = {"bboxes": regions} if node is LayersFromBoundingBoxes else {"x": 7, "y": 2}
            document = node.execute(image=pictures, mask=masks, if_counts_differ=policy, **extra)[
                "LAYERS"
            ]
            layers = document["layers"]
            output_images = torch.cat([layer["image"] for layer in layers])
            output_masks = torch.cat([layer["mask"] for layer in layers])
            torch.testing.assert_close(
                output_images[..., :3], pictures[: len(levels)].expand(-1, -1, -1, 3)
            )
            torch.testing.assert_close(output_images[..., 3], torch.ones(len(levels), 3, 5))
            torch.testing.assert_close(
                output_masks, torch.tensor(levels)[:, None, None].expand(-1, 3, 5)
            )
            assert [(layer["x"], layer["y"]) for layer in layers] == (
                [(index * 7, 2) for index in range(len(levels))]
                if node is LayersFromBoundingBoxes
                else [(7, 2)]
            )
