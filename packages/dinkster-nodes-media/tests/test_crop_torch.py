from __future__ import annotations

import io

import av
import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    Record,
    Region,
    RegionItem,
    Regions,
    SlotValue,
    TypeRegistry,
    assemble_video,
    disassemble_video,
    is_edited_image,
    is_edited_mask,
    materialize_image,
    save_video_stream,
    video_from_source,
)
from dinkster_media.image import register_types
from dinkster_media.image.crop import Crop
from dinkster_schema import elaborate


def test_imported_batch_crop_fits_unequal_masks_before_finding_the_crop() -> None:
    import asyncio

    from dinkster_api.v1 import IMAGE_TYPE, MASK_TYPE, Node, NodeSchema, Output, TypeExpr
    from dinkster_caches import MemoryLRUCache
    from dinkster_engine import Engine
    from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
    from dinkster_media.image.size import ImageInfo
    from dinkster_schema import build_node_types, build_schemas
    from dinkster_values import register_core_types
    from dinkster_workers import InProcessWorker

    pixels = torch.arange(8 * 10 * 3).reshape(1, 8, 10, 3).float() / 240

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.crop_source",
                body=(
                    Output("image", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("mask", TypeExpr.concrete(MASK_TYPE)),
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(image=pixels, mask=mask)

    async def run():
        nodes = (Crop, ImageInfo, Source)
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
        for source, bottom in (("BatchCropFromMask", 5), ("BatchCropFromMaskAdvanced", 6)):
            graph = migrate_node_replacements(
                Graph(
                    {
                        "source": GraphNode("test.crop_source"),
                        "crop": GraphNode(
                            source,
                            {
                                "original_images": Link("source", "image"),
                                "masks": Link("source", "mask"),
                                "crop_size_mult": 1.0,
                                "bbox_smooth_alpha": 0.0,
                            },
                        ),
                    }
                ),
                schemas,
            )
            result = await engine.run(graph, ["crop"], cache_enabled=False)
            outputs = result.outputs["crop"]
            torch.testing.assert_close(
                materialize_image(outputs["result_kind.result"].resolve()),
                pixels[:, 1:bottom, 4:9] if unequal else pixels[:, 1:2, 2:3],
            )
            assert outputs["regions"].resolve() == Regions(
                ((RegionItem(Region(4, 1, 5, bottom - 1) if unequal else Region(2, 1, 1, 1)),),),
                (8, 10),
            )

    for unequal in (True, False):
        mask = torch.zeros(1, 4, 4) if unequal else torch.zeros(1, 8, 10)
        mask[0, 1, 2] = 1
        asyncio.run(run())


def test_crop_matches_only_the_guide_to_the_input_canvas_and_count() -> None:
    pixels = torch.arange(3 * 8 * 10 * 3).reshape(3, 8, 10, 3).remainder(251).float() / 255
    masks = torch.zeros(2, 4, 5)
    masks[0, 0, 0] = 1
    masks[1, 2, 3] = 1
    settings = Record("mask", {"mask": masks, "box": Record("follow", {"smoothing": 0.0})})
    size = Record("resize to the first", {"method": "nearest-exact", "fit": "stretch"})
    for kind in ("image", "mask", "video"):
        value = pixels if kind == "image" else pixels[..., 0]
        if kind == "video":
            value = assemble_video((pixels.numpy() * 255).round().astype(np.uint8), fps=4)
        for policy, positions in (
            ("repeat the last", [(0, 0), (6, 4), (6, 4)]),
            ("cycle", [(0, 0), (6, 4), (0, 0)]),
        ):
            result = Crop.execute(
                input=SlotValue(kind, value),
                set_by=Record(
                    "mask", {**dict(settings), "if_sizes_differ": size, "if_counts_differ": policy}
                ),
            )
            expected = torch.stack(
                [pixels[i, y : y + 2, x : x + 2] for i, (x, y) in enumerate(positions)]
            )
            if kind == "video":
                decoded = disassemble_video(result["result_kind"]["result"])
                np.testing.assert_array_equal(
                    decoded["images"], (expected.numpy() * 255).round().astype(np.uint8)
                )
                assert decoded["fps"] == 4
            else:
                torch.testing.assert_close(
                    materialize_image(result["result_kind"]["result"]),
                    expected if kind == "image" else expected[..., 0],
                )
            assert result["regions"] == Regions(
                tuple((RegionItem(Region(x, y, 2, 2)),) for x, y in positions), (8, 10)
            )
            torch.testing.assert_close(
                materialize_image(result["set_by"]["mask"]), torch.ones(3, 2, 2)
            )
        with pytest.raises(ValueError, match="differ in size"):
            Crop.execute(
                input=SlotValue(kind, value),
                set_by=Record("mask", {**dict(settings), "if_sizes_differ": Record("stop", {})}),
            )


def test_crop_matches_region_frames_to_the_picture_count() -> None:
    pixels = torch.arange(3 * 8 * 10 * 3).reshape(3, 8, 10, 3).float() / 720
    for positions, expected_positions in (
        ([(0, 0), (6, 4)], [(0, 0), (6, 4), (6, 4)]),
        ([(0, 0), (6, 4), (2, 1), (8, 6)], [(0, 0), (6, 4), (2, 1)]),
    ):
        result = Crop.execute(
            input=SlotValue("image", pixels),
            set_by=Record(
                "region",
                {
                    "regions": Regions(
                        tuple((RegionItem(Region(x, y, 2, 2)),) for x, y in positions), (8, 10)
                    ),
                    "areas": Record("around_all", {"size": Record("as_cropped", {})}),
                    "box": Record("follow", {"smoothing": 0.0}),
                },
            ),
        )
        torch.testing.assert_close(
            materialize_image(result["result_kind"]["result"]),
            torch.stack(
                [
                    pixels[index, y : y + 2, x : x + 2]
                    for index, (x, y) in enumerate(expected_positions)
                ]
            ),
        )
        assert result["regions"] == Regions(
            tuple((RegionItem(Region(x, y, 2, 2)),) for x, y in expected_positions), (8, 10)
        )


def test_crop_gives_the_pixels_and_regions_worked_out_by_hand() -> None:
    image = torch.arange(2 * 8 * 10 * 3, dtype=torch.float32).reshape(2, 8, 10, 3)

    # Edges in percent of 10 x 8: 1 px left, 2 px top, 2 px right, nothing at
    # the bottom keeps x 1..8 and y 2..8 (7 x 6). A multiple of 4 shrinks it
    # toward its middle to x 2..6 and y 3..7.
    edges = Record(
        "edges",
        {"unit": "percent", "left": 10.0, "top": 25.0, "right": 20.0, "bottom": 0.0, "box": None},
    )
    result = Crop.execute(input=SlotValue("image", image), set_by=edges, multiple_of=4)
    cropped = result["result_kind"]["result"]
    assert is_edited_image(cropped)
    assert torch.equal(materialize_image(cropped), image[:, 3:7, 2:6])
    assert result["regions"] == Regions(((RegionItem(Region(2, 3, 4, 4)),),) * 2, (8, 10))

    # A box that follows each frame of a mask keeps one size and moves.
    mask = torch.zeros(2, 8, 10)
    mask[0, 0:2, 0:2] = 1
    mask[1, 4:6, 6:8] = 1
    by_mask = Record(
        "mask",
        {
            "mask": mask,
            "padding": 0,
            "grow": 1.0,
            "ratio": "free",
            "if_empty": "stop",
            "box": Record("follow", {"smoothing": 0.0}),
        },
    )
    result = Crop.execute(input=SlotValue("image", image), set_by=by_mask, multiple_of=1)
    assert torch.equal(result["result_kind"]["result"][0], image[0, 0:2, 0:2])
    assert torch.equal(result["result_kind"]["result"][1], image[1, 4:6, 6:8])
    assert torch.equal(result["set_by"]["mask"], torch.ones(2, 2, 2))
    assert result["regions"] == Regions(
        ((RegionItem(Region(0, 0, 2, 2)),), (RegionItem(Region(6, 4, 2, 2)),)), (8, 10)
    )

    first = RegionItem(Region(0, 1, 2, 3), "first", 0.25, track_id=0, properties={"reviewed": True})
    second = RegionItem(
        Region(6, 4, 3, 2), "second", 0.75, track_id=4, properties={"reviewed": False}
    )
    regions = Regions(((first, second),), (8, 10))
    for area in ("each_one", "around_all"):
        settings = Record(
            "region",
            {
                "regions": regions,
                "padding": 1,
                "areas": Record(area, {"size": Record("as_cropped", {})}),
                "box": Record("steady", {}),
            },
        )
        result = Crop.execute(input=SlotValue("image", image), set_by=settings)
        if area == "each_one":
            crops = result["result_kind"]["result"]
            assert len(crops) == 2
            assert is_edited_image(crops[0]) and is_edited_image(crops[1])
            assert torch.equal(materialize_image(crops[0]), image[:, 0:5, 0:3])
            assert torch.equal(materialize_image(crops[1]), image[:, 3:7, 5:10])
            assert result["regions"] == Regions(
                (
                    (
                        RegionItem(
                            Region(0, 0, 3, 5),
                            "first",
                            0.25,
                            track_id=0,
                            properties={"reviewed": True},
                        ),
                        RegionItem(
                            Region(5, 3, 5, 4),
                            "second",
                            0.75,
                            track_id=4,
                            properties={"reviewed": False},
                        ),
                    ),
                )
                * 2,
                (8, 10),
            )
        else:
            assert is_edited_image(result["result_kind"]["result"])
            assert torch.equal(
                materialize_image(result["result_kind"]["result"]), image[:, 0:7, 0:10]
            )
            assert result["regions"] == Regions(((RegionItem(Region(0, 0, 10, 7)),),) * 2, (8, 10))

        settings = Record(
            "region",
            {
                **dict(settings),
                "areas": Record(
                    area, {"size": Record("set", {"width": 8, "height": 8, "fit": "pad"})}
                ),
            },
        )
        sized = Crop.execute(input=SlotValue("mask", torch.ones(2, 8, 10)), set_by=settings)
        expected = torch.zeros(4 if area == "each_one" else 2, 8, 8)
        if area == "each_one":
            expected[:2, :, 1:6] = 1
            expected[2:, 1:7, :] = 1
        else:
            expected[:, 1:7, :] = 1
        assert torch.allclose(sized["result_kind"]["result"], expected)
        assert sized["regions"] == result["regions"]

    # A video cut moves its corner down to even pixels and evens its size, as
    # the engine records it: a mask kept at x 1..5, y 1..3 (5 x 3 at 1,1)
    # keeps 4 x 2 at 0,0, and the mask is cut to the same box.
    encoded = io.BytesIO()
    frames = np.zeros((2, 8, 10, 3), dtype=np.uint8)
    save_video_stream(assemble_video(frames, fps=4), encoded, container="mkv", codec="ffv1")
    video_mask = torch.zeros(2, 8, 10)
    video_mask[:, 1:4, 1:6] = 1
    steady = Record(
        "mask",
        {
            "mask": video_mask,
            "padding": 0,
            "grow": 1.0,
            "ratio": "free",
            "if_empty": "stop",
            "box": Record("steady", {}),
        },
    )
    video = video_from_source(encoded.getvalue())
    result = Crop.execute(input=SlotValue("video", video), set_by=steady, multiple_of=1)
    assert is_edited_mask(result["set_by"]["mask"])
    assert result["regions"] == Regions(((RegionItem(Region(0, 0, 4, 2)),),) * 2, (8, 10))
    assert np.asarray(disassemble_video(result["result_kind"]["result"])["images"]).shape == (
        2,
        2,
        4,
        3,
    )
    assert torch.equal(materialize_image(result["set_by"]["mask"]), video_mask[:, 0:2, 0:4])

    # A live Matroska header has no count. Each decoded frame still needs its
    # own crop footprint, rather than silently describing only the first.
    live = io.BytesIO()
    with av.open(live, mode="w", format="matroska", options={"live": "1"}) as container:
        stream = container.add_stream("ffv1", rate=4)
        stream.width, stream.height, stream.pix_fmt = 10, 8, "bgr0"
        for index in range(3):
            frame = av.VideoFrame.from_ndarray(
                np.full((8, 10, 3), index, dtype=np.uint8), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    result = Crop.execute(
        input=SlotValue("video", video_from_source(live.getvalue())),
        set_by=Record(
            "region",
            {
                "regions": Regions(((RegionItem(Region(0, 0, 4, 4)),),), (8, 10)),
                "areas": Record("around_all", {"size": Record("as_cropped", {})}),
                "box": Record("steady", {}),
            },
        ),
    )
    assert result["regions"] == Regions(((RegionItem(Region(0, 0, 4, 4)),),) * 3, (8, 10))
    assert np.asarray(disassemble_video(result["result_kind"]["result"])["images"]).shape == (
        3,
        4,
        4,
        3,
    )

    frames = np.zeros((3, 8, 10, 3), dtype=np.uint8)
    for index in range(3):
        frames[index, :4, :4, 0] = 30 + index
        frames[index, :6, 6:8, 1] = 90 + index
    encoded = io.BytesIO()
    save_video_stream(assemble_video(frames, fps=4), encoded, container="mkv", codec="ffv1")
    clip_regions = Regions(
        ((RegionItem(Region(0, 0, 4, 4), "left"), RegionItem(Region(6, 0, 2, 6), "right")),),
        (8, 10),
    )
    declared = elaborate(
        Crop.define_schema(),
        {"input": None},
        slot_variants={
            "input": "video",
            "set_by": "region",
            "set_by.box": "steady",
            "set_by.areas": "each_one",
            "set_by.areas.size": "set",
        },
    )
    assert dict(declared.slot_choices)["result_kind"] == "list"
    registry = TypeRegistry()
    register_types(registry)
    for fit in ("stretch", "pad"):
        result = Crop.execute(
            input=SlotValue(
                "video", registry.wrap("VIDEO", video_from_source(encoded.getvalue())).resolve()
            ),
            result_kind=Record("list", {}),
            set_by=Record(
                "region",
                {
                    "regions": clip_regions,
                    "areas": Record(
                        "each_one",
                        {"size": Record("set", {"width": 8, "height": 8, "fit": fit})},
                    ),
                    "box": Record("steady", {}),
                },
            ),
        )
        clips = result["result_kind"]["result"]
        assert isinstance(clips, list) and len(clips) == 2
        assert result["regions"] == Regions(clip_regions.frames * 3, (8, 10))
        for ordinal, clip in enumerate(clips):
            decoded = disassemble_video(clip)
            pixels = np.asarray(decoded["images"])
            assert pixels.shape == (3, 8, 8, 3)
            assert decoded["fps"] == 4
            expected = np.zeros((3, 8, 8, 3), dtype=pixels.dtype)
            for index in range(3):
                if ordinal == 1 and fit == "pad":
                    expected[index, :, 2:5, 1] = 90 + index
                else:
                    expected[index, :, :, ordinal] = (30 if ordinal == 0 else 90) + index
            np.testing.assert_array_equal(pixels, expected)
