"""Observable size operations on asymmetric image and mask inputs."""

import asyncio
from itertools import product
from unittest.mock import patch

import pytest
import torch
from dinkster_api.v1 import (
    CORE_INT,
    MASK_TYPE,
    Node,
    NodeSchema,
    Output,
    Record,
    TypeExpr,
    is_edited_media,
    materialize_image,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_media.image import register_types
from dinkster_media.image.size import ImageInfo, Pad, Resize, Transform
from dinkster_schema import build_node_types, build_schemas
from dinkster_schema.execution import use_needed_outputs
from dinkster_utilities.math import ComfyMathExpression
from dinkster_utilities.primitive import PrimitiveInt
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker


def test_resize_ffmpeg_matches_source_pixels_and_preserves_native_noop() -> None:
    source = ((torch.arange(84).reshape(1, 3, 7, 4) * 37 + 11) % 256).float() / 255
    # FFmpeg crop=4:3,scale=3:2:flags=bicubic,format=rgba64le on uint8 RGBA.
    expected = (
        torch.tensor(
            [
                [
                    [
                        [24235, 33719, 23838, 33438],
                        [37108, 46598, 23296, 32894],
                        [49999, 13285, 22732, 32350],
                    ],
                    [
                        [30388, 20513, 29974, 39606],
                        [43266, 19971, 29426, 39062],
                        [9955, 19424, 28902, 38518],
                    ],
                ]
            ],
            dtype=torch.float32,
        )
        / 65535
    )
    for value, pixels in (
        (source, expected),
        (source[..., :3], expected[..., :3]),
        (1 - source[..., 3], 1 - expected[..., 3]),
    ):
        result = Resize.execute(
            input=value,
            to=Record("size", {"width": 3, "height": 2, "fit": Record("fill and crop", {})}),
            method="bicubic (ffmpeg, 8-bit)",
        )["output"]
        torch.testing.assert_close(result, pixels, atol=0, rtol=0)
        native = value * 0.98765
        unchanged = Resize.execute(
            input=native,
            to=Record("size", {"width": 0, "height": 0, "fit": Record("fill and crop", {})}),
            method="bicubic (ffmpeg, 8-bit)",
        )["output"]
        torch.testing.assert_close(unchanged, native, atol=0, rtol=0)

    cropped = Resize.execute(
        input=source,
        to=Record("size", {"width": 4, "height": 3, "fit": Record("fill and crop", {})}),
        method="bicubic (ffmpeg, 8-bit)",
    )["output"]
    # A crop-only size change still runs the source pixel conversion.
    torch.testing.assert_close(
        cropped[0, 0, 0], torch.tensor([13059, 22530, 32002, 41632]) / 65535, atol=0, rtol=0
    )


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
            multiple_by="nearest, stretch",
            method="nearest-exact",
        )["output"]
        assert is_edited_media(inside)
        expected_inside = source.repeat_interleave(4, 2)
        expected_inside = expected_inside[:, torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1])]
        torch.testing.assert_close(materialize_image(inside), expected_inside)

    for channels in (3, 4):
        source = torch.full((1, 1, 2, channels), 0.3)
        for suffix, opacity in (("", 1.0), ("00", 0.0), ("40", 64 / 255)):
            fill = Record("color", {"color": "#204080" + suffix})
            expected = torch.tensor([32 / 255, 64 / 255, 128 / 255, opacity][:channels])
            padded = Pad.execute(
                input=source,
                pad=Record("by sides", {"left": 1, "top": 0, "right": 0, "bottom": 0}),
                fill=fill,
            )["output"]
            torch.testing.assert_close(padded[0, 0, 0], expected, atol=0, rtol=0)
            torch.testing.assert_close(padded[:, :, 1:], source, atol=0, rtol=0)


def test_resize_preserves_smoothing_and_crops_before_filtering() -> None:
    source = (torch.arange(360).reshape(2, 6, 10, 3) % 17).float() / 16
    for method in ("bilinear", "bicubic"):
        for antialias in (False, True):
            expected = torch.nn.functional.interpolate(
                source.movedim(-1, 1),
                size=(3, 5),
                mode=method,
                align_corners=False,
                antialias=antialias,
            ).movedim(1, -1)
            for fit in (Record("stretch", {}), Record("pad", {"fill": Record("edge", {})})):
                result = Resize.execute(
                    input=source,
                    to=Record("size", {"width": 5, "height": 3, "fit": fit}),
                    method=method,
                    antialias=antialias,
                )["output"]
                torch.testing.assert_close(materialize_image(result), expected, atol=0, rtol=0)

    source = (torch.arange(462).reshape(2, 7, 11, 3) % 29).float() / 28
    for transpose in (False, True):
        image = source.transpose(1, 2) if transpose else source
        cropped = image[:, 1:-1] if transpose else image[:, :, 1:-1]
        width, height = (13, 17) if transpose else (17, 13)
        expected = torch.nn.functional.interpolate(
            cropped.movedim(-1, 1), size=(height, width), mode="nearest-exact"
        ).movedim(1, -1)
        result = Resize.execute(
            input=image,
            to=Record(
                "size", {"width": width, "height": height, "fit": Record("fill and crop", {})}
            ),
            method="nearest-exact",
        )["output"]
        torch.testing.assert_close(materialize_image(result), expected, atol=0, rtol=0)

    source = (torch.arange(741).reshape(1, 13, 19, 3) % 29).float() / 28
    expected = torch.nn.functional.interpolate(
        source.movedim(-1, 1), size=(8, 12), mode="nearest-exact"
    ).movedim(1, -1)
    result = Resize.execute(
        input=source,
        to=Record("megapixels", {"megapixels": 74 / 1048576}),
        multiple=4,
        multiple_by="nearest, stretch",
        method="nearest-exact",
    )["output"]
    torch.testing.assert_close(materialize_image(result), expected, atol=0, rtol=0)

    source = source[:, :7, :11]
    expected = torch.zeros(1, 10, 12, 3)
    expected[:, 1:8] = torch.nn.functional.interpolate(
        source.movedim(-1, 1), size=(7, 12), mode="nearest-exact"
    ).movedim(1, -1)
    result = Resize.execute(
        input=source,
        to=Record(
            "size",
            {
                "width": 12,
                "height": 10,
                "fit": Record("pad", {"fill": Record("color", {"color": "#000000"})}),
            },
        ),
        method="nearest-exact",
    )["output"]
    torch.testing.assert_close(materialize_image(result), expected, atol=0, rtol=0)

    result = Resize.execute(input=source, to=Record("scale", {"scale": 0.01}), method="area")[
        "output"
    ]
    torch.testing.assert_close(result, torch.empty(1, 0, 0, 3), atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="Input and output sizes should be greater than 0"):
        Resize.execute(input=source, to=Record("scale", {"scale": 0.01}), method="nearest-exact")

    for method in ("nearest-exact", "bilinear", "area", "bicubic", "lanczos"):
        for fit in (
            Record("stretch", {}),
            Record("fill and crop", {}),
            Record("fit inside", {}),
            Record("pad", {"fill": Record("edge", {})}),
        ):
            result = Resize.execute(
                input=source,
                to=Record("size", {"width": 11, "height": 7, "fit": fit}),
                method=method,
            )
            torch.testing.assert_close(materialize_image(result["output"]), source, atol=0, rtol=0)
            if fit.key == "pad":
                torch.testing.assert_close(
                    result["to"]["fit"]["mask"], torch.zeros(1, 7, 11), atol=0, rtol=0
                )
    unchanged = Resize.execute(
        input=source,
        to=Record("size", {"width": 0, "height": 0, "fit": Record("stretch", {})}),
        method="lanczos",
    )["output"]
    torch.testing.assert_close(materialize_image(unchanged), source, atol=0, rtol=0)

    to = Record(
        "size",
        {
            "width": 1,
            "height": 4,
            "fit": Record("pad", {"fill": Record("color", {"color": "#ffffff"})}),
        },
    )
    result = Resize.execute(input=source, to=to, method="area")
    torch.testing.assert_close(result["output"], torch.ones(1, 4, 1, 3), atol=0, rtol=0)
    torch.testing.assert_close(result["to"]["fit"]["mask"], torch.ones(1, 4, 1), atol=0, rtol=0)
    with pytest.raises(RuntimeError, match="Input and output sizes should be greater than 0"):
        Resize.execute(input=source, to=to, method="nearest-exact")


def test_resize_multiple_crops_after_scaling_but_fits_padding_once() -> None:
    source = (torch.arange(741).reshape(1, 13, 19, 3) % 29).float() / 28
    for mode, scaled_size, crop in (
        ("lower, crop", (12, 18), True),
        ("lower, stretch", (12, 16), False),
        ("nearest, stretch", (12, 20), False),
    ):
        expected = torch.nn.functional.interpolate(
            source.movedim(-1, 1), size=scaled_size, mode="nearest-exact"
        ).movedim(1, -1)
        if crop:
            expected = expected[:, :, 1:17]
        result = Resize.execute(
            input=source,
            to=Record("scale", {"scale": 1.0}),
            multiple=4,
            multiple_by=mode,
            method="nearest-exact",
        )["output"]
        torch.testing.assert_close(materialize_image(result), expected, atol=0, rtol=0)

    for mode in ("lower, crop", "lower, stretch"):
        result = Resize.execute(
            input=source,
            to=Record(
                "size",
                {
                    "width": 12,
                    "height": 10,
                    "fit": Record("pad", {"fill": Record("color", {"color": "#000000"})}),
                },
            ),
            multiple=8,
            multiple_by=mode,
            method="nearest-exact",
        )
        expected = torch.zeros(1, 8, 8, 3)
        expected[:, 1:6] = torch.nn.functional.interpolate(
            source.movedim(-1, 1), size=(5, 8), mode="nearest-exact"
        ).movedim(1, -1)
        torch.testing.assert_close(result["output"], expected, atol=0, rtol=0)
        expected_mask = torch.ones(1, 8, 8)
        expected_mask[:, 1:6] = 0
        torch.testing.assert_close(result["to"]["fit"]["mask"], expected_mask, atol=0, rtol=0)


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
    assert is_edited_media(result)
    expected = torch.tensor(
        [[[1.0, 0.25, 0.0], [0.0, 0.75, 0.5]], [[0.0, 0.5, 1.0], [0.75, 0.0, 0.25]]],
        dtype=torch.float32,
    )
    torch.testing.assert_close(materialize_image(result), expected, atol=0, rtol=0)
    rotated = Transform.execute(input=source, rotate=90)["output"]
    assert is_edited_media(rotated)
    torch.testing.assert_close(
        materialize_image(rotated),
        torch.tensor(
            [[[0.5, 0.0], [0.75, 0.25], [0.0, 1.0]], [[0.25, 1.0], [0.0, 0.5], [0.75, 0.0]]],
            dtype=torch.float32,
        ),
        atol=0,
        rtol=0,
    )
    rgba = torch.ones((2, 2, 3, 4))
    rgba[1, ..., 3] = 0.5
    transformed = Transform.execute(input=rgba, rotate=90)["output"]
    assert is_edited_media(transformed)
    expected_rgba = torch.ones((2, 3, 2, 4))
    expected_rgba[1, ..., 3] = 0.5
    torch.testing.assert_close(materialize_image(transformed), expected_rgba, atol=0, rtol=0)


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


@pytest.mark.parametrize("count", [1, 3])
def test_image_info_after_megapixel_resize_of_4k_frames(count: int) -> None:
    source = torch.zeros(count, 2160, 3840, 3)
    source[:, ::7, ::2] = 1
    source[:, :2] = 1
    source[1:2] = 0.75
    resized = Resize.execute(input=source, to=Record("megapixels", {"megapixels": 0.5}))["output"]
    with (
        use_needed_outputs(("width", "height", "count", "image")),
        patch(
            "dinkster_media.image.size.open_media_window",
            side_effect=AssertionError("unexpected pixel read"),
        ),
    ):
        info = ImageInfo.execute(image=resized)
    assert info["image"] is resized
    assert (info["width"], info["height"], info["count"]) == (965, 543, count)
    expected = (
        torch.nn.functional.interpolate(
            source.movedim(-1, 1),
            size=(543, 965),
            mode="bicubic",
            antialias=True,
            align_corners=False,
        )
        .double()
        .mean()
        .item()
    )
    with use_needed_outputs(("average",)):
        assert ImageInfo.execute(image=resized)["average"] == pytest.approx(expected, abs=1e-6)


def test_imported_mask_resize_keeps_zero_sides_from_values_or_wires() -> None:
    mask = (torch.arange(154).reshape(2, 7, 11) % 29).float() / 28
    width, height = 0, 0

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.mask_size",
                body=(
                    Output("mask", TypeExpr.concrete(MASK_TYPE)),
                    Output("width", TypeExpr.concrete(CORE_INT)),
                    Output("height", TypeExpr.concrete(CORE_INT)),
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(mask=mask, width=width, height=height)

    async def run_imports():
        nonlocal width, height
        nodes = (Source, Resize, ImageInfo, ComfyMathExpression, PrimitiveInt)
        schemas = build_schemas(nodes)
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        for width, height in ((0, 3), (5, 0), (5, 3), (0, 0)):
            expected = (
                mask
                if (width, height) == (0, 0)
                else torch.nn.functional.interpolate(
                    mask.unsqueeze(1), size=(3, 5), mode="nearest-exact"
                ).squeeze(1)
            )
            for width_wired, height_wired, size_outputs in product((False, True), repeat=3):
                graph = migrate_node_replacements(
                    Graph(
                        {
                            "source": GraphNode("test.mask_size"),
                            "resize": GraphNode(
                                "ResizeMask",
                                {
                                    "mask": Link("source", "mask"),
                                    "width": Link("source", "width") if width_wired else width,
                                    "height": Link("source", "height") if height_wired else height,
                                    "keep_proportions": True,
                                    "upscale_method": "nearest-exact",
                                    "crop": "disabled",
                                },
                            ),
                            **(
                                {
                                    side: GraphNode(
                                        "dinkster.utilities.primitive_int",
                                        {"value": Link("resize", side)},
                                    )
                                    for side in ("width", "height")
                                }
                                if size_outputs
                                else {}
                            ),
                        }
                    ),
                    schemas,
                )
                result = await engine.run(
                    graph,
                    ["resize", "width", "height"] if size_outputs else ["resize"],
                    cache_enabled=False,
                )
                torch.testing.assert_close(
                    torch.as_tensor(
                        materialize_image(result.outputs["resize"]["output"].resolve())
                    ),
                    expected,
                    atol=0,
                    rtol=0,
                )
                if size_outputs:
                    assert result.outputs["width"]["INT"].resolve() == expected.shape[2]
                    assert result.outputs["height"]["INT"].resolve() == expected.shape[1]

    asyncio.run(run_imports())
