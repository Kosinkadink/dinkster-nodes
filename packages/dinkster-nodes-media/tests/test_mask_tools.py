"""Observable mask and placement results, one test per node."""

import asyncio
from unittest.mock import patch

import numpy as np
import pytest
import torch
from dinkster_api.v1 import (
    CORE_INT,
    IMAGE_TYPE,
    MASK_TYPE,
    REGION_TYPE,
    Curve,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Output,
    Record,
    Region,
    RegionItem,
    Regions,
    TypeExpr,
    materialize_image,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, EngineEvent
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_media.image import NODES, register_types
from dinkster_media.image.mask_tools import (
    AdjustMask,
    CombineMasks,
    CreateMask,
    MaskFromImage,
    MaskInfo,
)
from dinkster_media.image.paste import CompositeImages, PasteBack
from dinkster_media.image.size import ImageInfo
from dinkster_schema import build_node_types, build_schemas
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker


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
        shape=Record(
            "rectangle",
            {"x": 3, "y": 2, "shape_width": 3, "shape_height": 2, "origin": "center"},
        ),
        frames=2,
        level=Record("curve", {"curve": Curve(((0, 0.25), (1, 0.75)), "linear")}),
    )["mask"]
    expected = np.zeros((2, 4, 7), dtype="f")
    expected[0, 1:3, 2:5] = 0.25
    expected[1, 1:3, 2:5] = 0.75
    np.testing.assert_array_equal(result, expected)
    ends = {"start_x": 4, "start_y": 0, "end_x": 0, "end_y": 0}
    gradient = CreateMask.execute(
        size=Record("typed", {"width": 6, "height": 1}), shape=Record("gradient", ends)
    )["mask"]
    np.testing.assert_allclose(gradient, [[[0, 0.25, 0.5, 0.75, 1, 1]]])


def point(x: float, y: float, visible: bool = True) -> dict[str, object]:
    return {"x": x, "y": y, "visible": visible}


def test_create_mask_follows_wired_points_and_levels() -> None:
    # Points placed on an 8 x 4 frame, one polygon per frame, drawn on a 16 x 8 mask.
    corners = [
        [point(0, 0), point(2, 0), point(2, 2), point(0, 2)],
        [point(4, 1), point(6, 1), point(6, 3), point(4, 3)],
    ]
    moving = CreateMask.execute(
        size=Record("typed", {"width": 16, "height": 8}),
        shape=Record("polygon", {"points": {"width": 8, "height": 4, "frames": corners}}),
        frames=5,
        frames_from_wires=True,
    )["mask"]
    assert moving.shape == (2, 8, 16)
    assert moving[0, 2, 2] == 1 and moving[0, 5, 9] == 0
    assert moving[1, 2, 2] == 0 and moving[1, 5, 9] == 1
    # One frame of three points is a path: the shape's top left sits on each in turn, at each level.
    path = {"width": 10, "height": 6, "frames": [[point(0, 0), point(5, 1), point(7, 4, False)]]}
    bounds = {"x": 0, "y": 0, "shape_width": 2, "shape_height": 1, "origin": "top left"}
    followed = CreateMask.execute(
        size=Record("typed", {"width": 10, "height": 6}),
        shape=Record("rectangle", {**bounds, "position": path}),
        frames=1,
        frames_from_wires=True,
        level=Record("values", {"values": [1.0, 0.5, 0.25]}),
    )["mask"]
    expected = np.zeros((3, 6, 10), dtype="f")
    expected[0, 0, 0:2] = 1
    expected[1, 1, 5:7] = 0.5
    np.testing.assert_array_equal(followed, expected)
    held = CreateMask.execute(
        size=Record("typed", {"width": 10, "height": 6}),
        shape=Record(
            "rectangle",
            {**bounds, "position": {**path, "frames": [[point(0, 0), point(5, 1)]]}},
        ),
        frames=3,
        frames_from_wires=False,
    )["mask"]
    expected = np.zeros((3, 6, 10), dtype="f")
    expected[0, 0, :2] = 1
    expected[1:, 1, 5:7] = 1
    np.testing.assert_array_equal(held, expected)
    # Nothing else wired: a list of levels sets the frame count, one number keeps "frames".
    solid = {
        "size": Record("typed", {"width": 2, "height": 1}),
        "shape": Record("solid", {"value": 1.0}),
    }
    listed = CreateMask.execute(**solid, frames=5, level=Record("values", {"values": [1.0, 0.5]}))
    np.testing.assert_array_equal(listed["mask"][:, 0, 0], [1.0, 0.5])
    single = CreateMask.execute(**solid, frames=3, level=Record("values", {"values": 0.25}))
    np.testing.assert_array_equal(single["mask"][:, 0, 0], [0.25, 0.25, 0.25])
    # A typed polygon is steady and follows a list of levels; one wired frame must agree with it.
    square = Record("polygon", {"points": {"width": 8, "height": 4, "frames": corners[:1]}})
    steady = CreateMask.execute(
        size=Record("typed", {"width": 16, "height": 8}),
        shape=square,
        level=Record("values", {"values": [1.0, 0.5]}),
    )["mask"]
    assert steady.shape == (2, 8, 16) and steady[1, 2, 2] == 0.5
    with pytest.raises(ValueError, match="points 1, values 2"):
        CreateMask.execute(
            size=Record("typed", {"width": 16, "height": 8}),
            shape=square,
            frames_from_wires=True,
            level=Record("values", {"values": [1.0, 0.5]}),
        )
    with pytest.raises(ValueError, match="position 3, values 2"):
        CreateMask.execute(
            size=Record("typed", {"width": 10, "height": 6}),
            shape=Record("ellipse", {**bounds, "position": path}),
            frames_from_wires=True,
            level=Record("values", {"values": [1.0, 0.5]}),
        )


def test_mask_from_image_selects_color_and_wrapped_hue() -> None:
    image = np.array([[[[1, 0, 0], [0, 1, 0], [1, 0, 0.1]]]], dtype="f")
    exact = MaskFromImage.execute(
        image=image,
        source=Record(
            "color",
            {
                "color": "#ff0000",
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

    grey_alpha = np.array([[[[0.2, 0.7], [0.6, 0.1]]]], dtype="f")
    for name, expected_channel in (("green", 0), ("alpha", 1)):
        mask = MaskFromImage.execute(image=grey_alpha, source=Record("channel", {"channel": name}))[
            "mask"
        ]
        np.testing.assert_array_equal(mask, grey_alpha[..., expected_channel])

    first = np.broadcast_to(np.array([0.1, 0.8, 0.9], dtype="f")[:, None, None, None], (3, 3, 5, 3))
    second = np.broadcast_to(np.array([0.2, 0.3], dtype="f")[:, None, None, None], (2, 7, 11, 3))
    for policy, values in (
        ("repeat the last", [0.1, 0.5, 0.6]),
        ("cycle", [0.1, 0.5, 0.7]),
        ("stop at the shorter", [0.1, 0.5]),
    ):
        difference = MaskFromImage.execute(
            image=first.copy(),
            source=Record("difference", {"second": second.copy()}),
            if_sizes_differ=Record(
                "resize to the first", {"method": "nearest-exact", "fit": "stretch"}
            ),
            if_counts_differ=policy,
        )["mask"]
        expected = np.broadcast_to(np.array(values)[:, None, None], (len(values), 3, 5))
        np.testing.assert_allclose(difference, expected, atol=1e-7)


def test_combine_masks_subtracts_all_inputs_in_order() -> None:
    masks = Members(
        Item(str(i), np.array([[value]], dtype="f"))
        for i, value in enumerate(([0.9, 0.4], [0.2, 0.1], [0.3, 0.8]))
    )
    result = CombineMasks.execute(masks=masks, operation="subtract")["mask"]
    np.testing.assert_allclose(result, [[[0.4, 0]]], atol=1e-7)

    first = np.broadcast_to(np.array([0.5, 0.8], dtype="f")[:, None, None], (2, 2, 3)).copy()
    second = np.array([0.1, 0.2, 0.3], dtype="f")[:, None, None]
    paired = Members((Item("first", first), Item("second", second)))
    result = CombineMasks.execute(masks=paired, operation="subtract", x=1)["mask"]
    expected = first[[0, 1, 1]].copy()
    expected[:, 0, 1] = [0.4, 0.6, 0.5]
    np.testing.assert_allclose(result, expected, atol=1e-7)
    np.testing.assert_array_equal(first[:, 0, 1], np.array([0.5, 0.8], dtype="f"))


def test_mask_info_reports_each_frame_region_and_empty_frame() -> None:
    mask = np.zeros((2, 4, 7), dtype="f")
    mask[0, 1:3, 2:5] = 0.5
    info = MaskInfo.execute(mask=mask)
    assert info["area"] == [6, 0] and info["empty"] == [False, True]
    assert info["region"] == Regions(
        (
            (RegionItem(Region(2, 1, 3, 2), mask=mask[0]),),
            (RegionItem(Region(0, 0, 0, 0), mask=mask[1]),),
        ),
        (4, 7),
    )
    np.testing.assert_allclose(info["average"], [3 / 28, 0])


@pytest.mark.parametrize("info_node", [MaskInfo, ImageInfo])
def test_info_output_demand_recovers_full_results_after_width_only(info_node: type[Node]) -> None:
    mask = np.zeros((2, 4, 7), dtype="f")
    mask[0, 1:3, 2:5] = 0.5
    is_mask = info_node is MaskInfo
    media = mask if is_mask else np.repeat(mask[..., None], 3, axis=-1)
    input_name = "mask" if is_mask else "image"

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.info_source",
                body=(Output("media", TypeExpr.concrete(MASK_TYPE if is_mask else IMAGE_TYPE)),),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(media=media)

    class Width(Node):
        @classmethod
        def define_schema(cls):
            integer = TypeExpr.concrete(CORE_INT)
            return NodeSchema(
                "test.info_width",
                body=(Input("width", integer, preserve_precision=False), Output("value", integer)),
            )

        @classmethod
        def execute(cls, width):
            return cls.outputs(value=width)

    async def scenario():
        nodes = (Source, info_node, Width)
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        worker = InProcessWorker(build_node_types(nodes), registry)
        events: list[EngineEvent] = []
        engine = Engine(
            schemas=build_schemas(nodes),
            registry=registry,
            worker=worker,
            cache=MemoryLRUCache(),
            on_event=events.append,
        )
        graph = Graph(
            {
                "source": GraphNode("test.info_source"),
                "info": GraphNode(
                    info_node.schema().node_type, {input_name: Link("source", "media")}
                ),
                "width": GraphNode("test.info_width", {"width": Link("info", "width")}),
            }
        )
        try:
            with (
                patch(
                    "dinkster_media.image.mask_tools.array",
                    side_effect=AssertionError("pixel read"),
                ),
                patch(
                    "dinkster_media.image.size.open_media_window",
                    side_effect=AssertionError("pixel read"),
                ),
            ):
                first = await engine.run(graph, ["width"])
                assert first.outputs["width"]["value"].resolve() == 7
                replay = await engine.run(graph, ["width"])
                assert "info" in replay.cached
            finished = next(
                event
                for event in events
                if event.node_id == "info" and event.kind == "node_finished"
            )
            assert set(finished.detail["unmadeOutputs"]) == {
                out.id for out in info_node.schema().outputs
            } - {"width"}
            expanded = await engine.run(graph, ["info"])
            assert "info" in expanded.executed
            values = {name: value.resolve() for name, value in expanded.outputs["info"].items()}
            assert (values["width"], values["height"], values["count"]) == (7, 4, 2)
            if is_mask:
                assert values["area"] == [6, 0]
                assert values["empty"] == [False, True]
                np.testing.assert_allclose(values["average"], [3 / 28, 0])
                assert values["region"].frames[0][0].box == Region(2, 1, 3, 2)
            else:
                assert values["average"] == pytest.approx(3 / 56)
                assert values["ratio"] == 1.75
                np.testing.assert_allclose(materialize_image(values["image"]), media)
            recovered = await engine.run(graph, ["info", "width"])
            assert "info" in recovered.cached
            assert recovered.outputs["width"]["value"].resolve() == 7
            assert set(recovered.outputs["info"]) == {out.id for out in info_node.schema().outputs}
        finally:
            await worker.close()

    asyncio.run(scenario())


def test_paste_back_resizes_each_crop_to_its_own_region() -> None:
    original = np.zeros((2, 4, 7, 3), dtype="f")
    crop = np.stack([np.ones((2, 2, 3), dtype="f"), np.full((2, 2, 3), 0.5, dtype="f")])
    boxes = Regions(((RegionItem(Region(1, 1, 3, 2)),), (RegionItem(Region(4, 0, 2, 3)),)))
    result = PasteBack.execute(original=original, crop=crop, region=boxes)["image"]
    expected = np.zeros_like(original)
    expected[0, 1:3, 1:4] = 1
    expected[1, :3, 4:6] = 0.5
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(original, np.zeros_like(original))
    steady = PasteBack.execute(original=original, crop=crop, region=Regions((boxes.frames[0],)))[
        "image"
    ]
    expected = np.zeros_like(original)
    expected[0, 1:3, 1:4] = 1
    expected[1, 1:3, 1:4] = 0.5
    np.testing.assert_array_equal(steady, expected)

    soft = np.zeros((4, 7), dtype="f")
    soft[1, 3] = 0.25
    many = Regions(((RegionItem(Region(-1, 0, 2, 2)), RegionItem(Region(2, 1, 3, 2), mask=soft)),))
    placed = PasteBack.execute(original=original, crop=crop, region=many)["image"]
    expected = np.zeros_like(original)
    expected[0, :2, 0] = 1
    expected[1, :2, 0] = 0.5
    expected[0, 1, 3] = 0.25
    expected[1, 1, 3] = 0.125
    np.testing.assert_array_equal(placed, expected)
    empty = PasteBack.execute(original=original, crop=crop, region=Regions(((),)))["image"]
    np.testing.assert_array_equal(empty, original)
    three = np.zeros((3, 4, 7, 3), dtype="f")
    for policy, last_box, last_value, count in (
        ("repeat the last", (slice(0, 3), slice(4, 6)), 0.5, 3),
        ("cycle", (slice(1, 3), slice(1, 4)), 1.0, 3),
        ("stop at the shorter", (slice(0, 3), slice(4, 6)), 0.5, 2),
    ):
        actual = PasteBack.execute(
            original=three, crop=crop, region=boxes, if_counts_differ=policy
        )["image"]
        expected = three[:count].copy()
        expected[0, 1:3, 1:4] = 1
        expected[1, :3, 4:6] = 0.5
        expected[-1, last_box[0], last_box[1]] = last_value
        np.testing.assert_array_equal(actual, expected)

    wired = np.array([[[0.25]], [[0.75]]], dtype="f")
    embedded = Regions(((RegionItem(Region(1, 1, 3, 2), mask=np.zeros((4, 7))),),))
    for policy, weights in (
        ("repeat the last", [0.25, 0.75, 0.75]),
        ("cycle", [0.25, 0.75, 0.25]),
        ("stop at the shorter", [0.25]),
    ):
        actual = PasteBack.execute(
            original=three,
            crop=crop[:1],
            region=embedded,
            mask=wired,
            if_counts_differ=policy,
        )["image"]
        expected = three[: len(weights)].copy()
        for index, weight in enumerate(weights):
            expected[index, 1:3, 1:4] = weight
        np.testing.assert_array_equal(actual, expected)

    weight = np.array([[[0, 0.5], [1, 0.25]]], dtype="f")
    for background_channels, crop_channels in ((3, 3), (3, 4), (4, 3), (4, 4)):
        background = np.broadcast_to([0.25, 0.5, 0.75, 0.5], (1, 4, 5, 4)).copy()
        piece = np.broadcast_to([0.75, 0.25, 0.5, 0.25], (1, 2, 2, 4)).copy()
        if background_channels == 3:
            background[..., 3] = 1
        if crop_channels == 3:
            piece[..., 3] = 1
        for policy in ("show the original", "stay see-through"):
            expected = background.copy()
            if policy == "stay see-through":
                patch = (
                    background[:, 1:3, 2:4] * (1 - weight[..., None]) + piece * weight[..., None]
                )
            else:
                alpha = piece[..., 3:] * weight[..., None]
                output_alpha = alpha + background[:, 1:3, 2:4, 3:] * (1 - alpha)
                colors = (
                    piece[..., :3] * alpha
                    + background[:, 1:3, 2:4, :3] * background[:, 1:3, 2:4, 3:] * (1 - alpha)
                ) / output_alpha
                patch = np.concatenate((colors, output_alpha), axis=-1)
            expected[:, 1:3, 2:4] = patch
            if background_channels == 3 and (policy == "show the original" or crop_channels == 3):
                expected = expected[..., :3]
            actual = PasteBack.execute(
                original=background[..., :background_channels],
                crop=piece[..., :crop_channels],
                region=Regions(((RegionItem(Region(2, 1, 2, 2)),),)),
                mask=weight,
                see_through_parts=policy,
            )["image"]
            np.testing.assert_allclose(actual, expected)
            if policy == "stay see-through":
                graph = migrate_node_replacements(
                    Graph(
                        {
                            "paste": GraphNode(
                                "ImageUncropByMask",
                                {
                                    "destination": background[..., :background_channels],
                                    "source": piece[..., :crop_channels],
                                    "bbox": Regions(((RegionItem(Region(2, 1, 2, 2)),),)),
                                    "mask": weight,
                                },
                            )
                        }
                    ),
                    {PasteBack.schema().node_type: PasteBack.schema()},
                )
                imported = PasteBack.execute(**graph.nodes["paste"].inputs)["image"]
                np.testing.assert_allclose(imported, expected)

    original = np.full((1, 9, 11, 3), 0.2, dtype="f")
    piece = torch.arange(7 * 5 * 3).reshape(1, 7, 5, 3).remainder(5).float() / 4
    schema = PasteBack.schema()
    graph = migrate_node_replacements(
        Graph(
            {
                "paste": GraphNode(
                    "BatchUncrop",
                    {
                        "original_images": original,
                        "cropped_images": piece,
                        "bboxes": Regions(((RegionItem(Region(2, 3, 4, 3)),),)),
                        "border_blending": 0,
                        "crop_rescale": 1,
                        "border_top": False,
                        "border_bottom": False,
                        "border_left": False,
                        "border_right": False,
                    },
                )
            }
        ),
        {schema.node_type: schema},
    )
    for settings, antialias in (({}, True), ({"antialias": False}, False)):
        actual = PasteBack.execute(**{**graph.nodes["paste"].inputs, **settings})["image"]
        expected = original.copy()
        expected[:, 3:6, 2:6] = (
            torch.nn.functional.interpolate(
                piece.permute(0, 3, 1, 2),
                size=(3, 4),
                mode="bicubic",
                align_corners=False,
                antialias=antialias,
            )
            .permute(0, 2, 3, 1)
            .clamp(0, 1)
            .numpy()
        )
        np.testing.assert_allclose(actual, expected, atol=1e-7)

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.paste_source",
                body=(
                    Output("original", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("crop", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("mask", TypeExpr.concrete(MASK_TYPE)),
                    Output("region", TypeExpr.concrete(REGION_TYPE)),
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(
                original=original,
                crop=piece,
                mask=np.arange(35, dtype="f").reshape(1, 7, 5) % 7 / 6,
                region=Regions(((RegionItem(Region(2, 3, 4, 3)),),)),
            )

    async def current_graph_defaults():
        nodes = (PasteBack, Source)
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
        for method in ("bilinear", "bicubic"):
            for settings, antialias in (({}, True), ({"antialias": False}, False)):
                graph = migrate_node_replacements(
                    Graph(
                        {
                            "source": GraphNode("test.paste_source"),
                            "paste": GraphNode(
                                schema.node_type,
                                {
                                    **{
                                        key: Link("source", key)
                                        for key in ("original", "crop", "region")
                                    },
                                    "method": method,
                                    **settings,
                                },
                            ),
                        }
                    ),
                    schemas,
                )
                result = await engine.run(graph, ["paste"], cache_enabled=False)
                actual = result.outputs["paste"]["image"].resolve()
                expected = original.copy()
                expected[:, 3:6, 2:6] = (
                    torch.nn.functional.interpolate(
                        piece.permute(0, 3, 1, 2),
                        size=(3, 4),
                        mode=method,
                        align_corners=False,
                        antialias=antialias,
                    )
                    .permute(0, 2, 3, 1)
                    .clamp(0, 1)
                    .numpy()
                )
                np.testing.assert_allclose(actual, expected, atol=1e-7)

        for square in (False, True):
            graph = migrate_node_replacements(
                Graph(
                    {
                        "source": GraphNode("test.paste_source"),
                        "paste": GraphNode(
                            "BatchUncropAdvanced",
                            {
                                "original_images": Link("source", "original"),
                                "cropped_images": Link("source", "crop"),
                                "cropped_masks": Link("source", "mask"),
                                "combined_crop_mask": Link("source", "mask"),
                                "combined_bounding_box": Link("source", "region"),
                                "bboxes": Link("source", "region"),
                                "border_blending": 0,
                                "crop_rescale": 1,
                                "use_combined_mask": False,
                                "use_square_mask": square,
                            },
                        ),
                    }
                ),
                schemas,
            )
            result = await engine.run(graph, ["paste"], cache_enabled=False)
            expected = original.copy()
            fitted = (
                torch.nn.functional.interpolate(
                    piece.permute(0, 3, 1, 2),
                    size=(3, 4),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
                .permute(0, 2, 3, 1)
                .clamp(0, 1)
                .numpy()
            )
            coverage = (
                1
                if square
                else torch.nn.functional.interpolate(
                    torch.from_numpy(np.arange(35, dtype="f").reshape(1, 1, 7, 5) % 7 / 6),
                    size=(3, 4),
                    mode="bicubic",
                    align_corners=False,
                    antialias=True,
                )
                .clamp(0, 1)
                .permute(0, 2, 3, 1)
                .numpy()
            )
            expected[:, 3:6, 2:6] = fitted * coverage + 0.2 * (1 - coverage)
            np.testing.assert_allclose(
                result.outputs["paste"]["image"].resolve(), expected, atol=1e-7
            )

    asyncio.run(current_graph_defaults())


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
    for policy, expected_values in (
        ("repeat the last", [0.1, 0.6, 0.6]),
        ("cycle", [0.1, 0.6, 0.1]),
        ("stop at the shorter", [0.1, 0.6]),
    ):
        actual = CompositeImages.execute(
            background=np.zeros((3, 1, 1, 3), dtype="f"),
            foreground=np.array([0.4, 0.8], dtype="f").reshape(2, 1, 1, 1).repeat(3, axis=-1),
            mask=np.array([0.25, 0.75], dtype="f").reshape(2, 1, 1),
            at=Record("position", {"x": 0, "y": 0}),
            if_counts_differ=policy,
        )["image"]
        np.testing.assert_allclose(
            actual[:, 0, 0], np.array(expected_values)[:, None].repeat(3, axis=-1)
        )

    pictures = (np.arange(3 * 5 * 7 * 3).reshape(3, 5, 7, 3) % 23).astype("f") / 23
    masks = (np.arange(3 * 9 * 4).reshape(3, 9, 4) % 11).astype("f") / 11

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.source",
                body=(
                    Output("destination", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("source", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("pictures", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("masks", TypeExpr.concrete(MASK_TYPE)),
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(
                destination=np.full_like(background, [0.2, 0.8, 0.3]),
                source=np.full_like(background, [0.7, 0.1, 0.9]),
                pictures=pictures,
                masks=masks,
            )

    async def imported_difference():
        nodes = (*NODES, Source)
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
        for factor, expected in ((0, [0.2, 0.8, 0.3]), (0.4, [0, 0.76, 0]), (1, [0, 0.7, 0])):
            graph = migrate_node_replacements(
                Graph(
                    {
                        "source": GraphNode("test.source"),
                        "blend": GraphNode(
                            "ImageBlend",
                            {
                                "image1": Link("source", "destination"),
                                "image2": Link("source", "source"),
                                "blend_factor": factor,
                                "blend_mode": "difference",
                            },
                        ),
                    }
                ),
                schemas,
            )
            result = await engine.run(graph, ["blend"], cache_enabled=False)
            np.testing.assert_allclose(
                result.outputs["blend"]["image"].resolve(),
                np.full_like(background, expected),
                atol=1e-7,
            )

        graph = migrate_node_replacements(
            Graph(
                {
                    "source": GraphNode("test.source"),
                    "draw": GraphNode(
                        "DrawMaskOnImage",
                        {
                            "image": Link("source", "pictures"),
                            "mask": Link("source", "masks"),
                            "color": "0, 0, 0",
                        },
                    ),
                }
            ),
            schemas,
        )
        result = await engine.run(graph, ["draw"], cache_enabled=False)
        fitted = masks[:, [0, 2, 4, 6, 8]][:, :, [0, 0, 1, 2, 2, 3, 3]]
        np.testing.assert_array_equal(
            result.outputs["draw"]["image"].resolve(), pictures * (1 - fitted[..., None])
        )

    asyncio.run(imported_difference())
