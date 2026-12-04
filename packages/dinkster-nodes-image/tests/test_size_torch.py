"""Observable size operations on asymmetric image and mask inputs."""

import torch
from dinkster_api.v1 import Record
from dinkster_image.size import ImageInfo, Pad, Resize, Transform


def test_resize_keeps_kind_and_pads_only_added_pixels() -> None:
    mask = torch.tensor([[[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]]])
    for source in (mask, mask.unsqueeze(-1).expand(-1, -1, -1, 3)):
        result = Resize.execute(
            input=source,
            to=Record(
                "size",
                {"width": 6, "height": 6, "fit": Record("pad", {"fill": Record("edge", {})})},
            ),
            method="nearest-exact",
        )
        expected = source.repeat_interleave(2, 1).repeat_interleave(2, 2)
        torch.testing.assert_close(result["output"][:, 1:5], expected)
        torch.testing.assert_close(result["output"][:, :1], expected[:, :1])
        added = result["to"]["fit"]["mask"]
        torch.testing.assert_close(added[:, 1:5], torch.zeros((1, 4, 6)))
        torch.testing.assert_close(added[:, (0, 5)], torch.ones((1, 2, 6)))
        inside = Resize.execute(
            input=source,
            to=Record("size", {"width": 12, "height": 12, "fit": Record("fit inside", {})}),
            multiple=3,
            method="nearest-exact",
        )["output"]
        expected_inside = source.repeat_interleave(4, 2)
        expected_inside = expected_inside[:, torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1])]
        torch.testing.assert_close(inside, expected_inside)


def test_pad_mirrors_large_borders_and_returns_added_area() -> None:
    source = torch.tensor([[[0.0, 0.25, 1.0]]])
    result = Pad.execute(
        input=source,
        pad=Record("by sides", {"left": 3, "top": 1, "right": 1, "bottom": 0}),
        fill=Record("mirror", {}),
    )
    expected = torch.tensor([[[0.25, 1.0, 0.25, 0.0, 0.25, 1.0, 0.25]]]).expand(1, 2, 7)
    torch.testing.assert_close(result["output"], expected)
    torch.testing.assert_close(
        result["mask"],
        torch.tensor([[[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]]]),
    )


def test_transform_keeps_kind_and_rotates_non_square_batches() -> None:
    source = torch.tensor(
        [[[0.0, 0.25, 1.0], [0.5, 0.75, 0.0]], [[1.0, 0.5, 0.0], [0.25, 0.0, 0.75]]]
    )
    result = Transform.execute(input=source, flip="horizontal")["output"]
    # Add Layer's canonical rendition is an 8-bit raster, including mask planes.
    expected = (
        torch.tensor(
            [[[255, 64, 0], [0, 191, 128]], [[0, 128, 255], [191, 0, 64]]],
            dtype=torch.float32,
        )
        / 255
    )
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    rotated = Transform.execute(input=source, rotate=90)["output"]
    torch.testing.assert_close(
        rotated,
        torch.tensor(
            [[[128, 0], [191, 64], [0, 255]], [[64, 255], [0, 128], [191, 0]]],
            dtype=torch.float32,
        )
        / 255,
        atol=0,
        rtol=0,
    )
    rgba = torch.ones((2, 2, 3, 4))
    rgba[1, ..., 3] = 0.5
    transformed = Transform.execute(input=rgba, rotate=90)["output"]
    expected_rgba = torch.ones((2, 3, 2, 4))
    expected_rgba[1, ..., 3] = 128 / 255
    torch.testing.assert_close(transformed, expected_rgba, atol=0, rtol=0)


def test_image_info_reports_dimensions_and_pixel_statistics() -> None:
    source = torch.arange(36, dtype=torch.float32).reshape(2, 2, 3, 3) / 35
    result = ImageInfo.execute(image=source)
    assert result["image"] is source
    assert {name: value for name, value in result.items() if name != "image"} == {
        "width": 3,
        "height": 2,
        "count": 2,
        "ratio": 1.5,
        "megapixels": 0.000006,
        "average": 0.5,
    }
