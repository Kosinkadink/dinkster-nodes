"""Shared matching preserves frame identity, image planes and mask coverage."""

import pytest
import torch
import torch.nn.functional as F
from dinkster_api.v1 import Record
from dinkster_pack_helpers.batch_resize import (
    match_batch_counts,
    match_image_transparency,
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
        outputs = match_image_transparency(inputs)
        for original, output in zip(inputs, outputs, strict=True):
            if original.shape[-1] == 3:
                torch.testing.assert_close(output[..., :3], rgb)
                torch.testing.assert_close(output[..., 3], torch.ones((1, 1, 2)))
            else:
                torch.testing.assert_close(output, rgba)
    torch.testing.assert_close(match_image_transparency([rgb])[0], rgb)
    for width in (3, 4):
        mask = torch.arange(width, dtype=torch.float32).reshape(1, 1, width)
        torch.testing.assert_close(match_image_transparency([rgba, mask])[1], mask)
        torch.testing.assert_close(match_image_transparency([rgb, mask])[0], rgb)
