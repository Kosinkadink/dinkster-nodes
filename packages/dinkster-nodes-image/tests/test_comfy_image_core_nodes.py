"""Public core image interfaces and alpha-preserving inversion."""

import asyncio

import numpy as np
import torch
from dinkster_api.v1 import IMAGE_TYPE, Item, Members, Node, NodeSchema, Output, TypeExpr
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_image import register_types
from dinkster_image.ported.image_core import (
    ImageInvert,
)
from dinkster_image.ported.image_transform import ImageAddNoise, ImageStitch
from dinkster_schema import build_node_types, build_schemas
from dinkster_values import TypeRegistry, register_core_types
from dinkster_workers import InProcessWorker


def test_inversion_preserves_alpha_and_source_pixels() -> None:
    source = np.array([[[[0.0, 0.25, 0.75, 0.125], [1.0, 0.5, -0.5, 0.875]]]], dtype=np.float32)
    original = source.copy()
    result = ImageInvert.execute(image=source)["IMAGE"]
    np.testing.assert_array_equal(
        result, np.array([[[[1.0, 0.75, 0.25, 0.125], [0.0, 0.5, 1.5, 0.875]]]], dtype=np.float32)
    )
    np.testing.assert_array_equal(source, original)
    rgb = ImageInvert.execute(image=source[..., :3])["IMAGE"]
    np.testing.assert_array_equal(
        rgb, np.array([[[[1.0, 0.75, 0.25], [0.0, 0.5, 1.5]]]], dtype=np.float32)
    )


def test_stitch_uses_selected_resize_method_only_when_matching_sizes() -> None:
    first = torch.full((1, 2, 4, 3), 0.25)
    second = torch.tensor([0.0, 1.0]).reshape(1, 1, 2, 1).expand(-1, -1, -1, 3)
    arguments = dict(
        items=Members((Item("item0", first), Item("item1", second))),
        direction="right",
        spacing_width=0,
        spacing_color="black",
    )
    matched = ImageStitch.execute(**arguments, match_image_size=True, method="nearest-exact")[
        "IMAGE"
    ]
    expected = torch.cat((first, second.repeat_interleave(2, 1).repeat_interleave(2, 2)), dim=2)
    torch.testing.assert_close(matched, expected, atol=0, rtol=0)
    padded = torch.cat((second, torch.zeros_like(second)), dim=1)
    for method in ("nearest-exact", "bicubic", "lanczos"):
        unmatched = ImageStitch.execute(**arguments, match_image_size=False, method=method)["IMAGE"]
        torch.testing.assert_close(unmatched, torch.cat((first, padded), dim=2), atol=0, rtol=0)
    patterned = (torch.arange(360).reshape(2, 6, 10, 3) % 17).float() / 16
    for method in ("bilinear", "bicubic"):
        for antialias in (False, True):
            expected = torch.nn.functional.interpolate(
                patterned.movedim(-1, 1),
                size=(2, 3),
                mode=method,
                align_corners=False,
                antialias=antialias,
            ).movedim(1, -1)
            result = ImageStitch.execute(
                items=Members((Item("item0", first), Item("item1", patterned))),
                direction="right",
                match_image_size=True,
                method=method,
                antialias=antialias,
                spacing_width=0,
                spacing_color="black",
            )["IMAGE"]
            torch.testing.assert_close(
                result, torch.cat((first.expand(2, -1, -1, -1), expected), dim=2), atol=0, rtol=0
            )
    for height, resized_width in ((8, 12), (1, 1)):
        mask = torch.full((1, height, 12), 0.25)
        small_mask = torch.full((1, 4, 6), 0.75)
        for second_input in (small_mask, small_mask.unsqueeze(-1).repeat(1, 1, 1, 3)):
            matched_mask = ImageStitch.execute(
                items=Members((Item("item0", mask), Item("item1", second_input))),
                direction="right",
                match_image_size=True,
                spacing_width=2,
                spacing_color="white",
            )["IMAGE"]
            expected_mask = torch.cat(
                (
                    mask,
                    torch.ones((1, height, 2)),
                    torch.full((1, height, resized_width), 191 / 255),
                ),
                dim=2,
            )
            torch.testing.assert_close(matched_mask, expected_mask)


def test_stitch_mixed_inputs_follow_first_kind_and_preserve_pixels() -> None:
    picture = torch.tensor([[[[0.0, 0.3, 0.9, 0.8], [0.6, 0.0, 0.3, 0.1]]]])
    mask = torch.tensor([[[0.2, 0.7]], [[0.4, 0.9]]])
    original_picture, original_mask = picture.clone(), mask.clone()
    settings = dict(match_image_size=False, spacing_width=2, spacing_color="white")
    picture_result = ImageStitch.execute(
        items=Members((Item("a", picture), Item("b", mask))), direction="left", **settings
    )["IMAGE"]
    expected_picture = torch.tensor(
        [
            [
                [
                    [0.2] * 4,
                    [0.7] * 4,
                    [1.0] * 4,
                    [1.0] * 4,
                    [0.0, 0.3, 0.9, 0.8],
                    [0.6, 0.0, 0.3, 0.1],
                ]
            ],
            [
                [
                    [0.4] * 4,
                    [0.9] * 4,
                    [1.0] * 4,
                    [1.0] * 4,
                    [0.0, 0.3, 0.9, 0.8],
                    [0.6, 0.0, 0.3, 0.1],
                ]
            ],
        ]
    )
    torch.testing.assert_close(picture_result, expected_picture)
    mask_result = ImageStitch.execute(
        items=Members((Item("b", mask), Item("a", picture))), direction="down", **settings
    )["IMAGE"]
    expected_mask = torch.tensor(
        [
            [[0.2, 0.7], [1.0, 1.0], [1.0, 1.0], [0.4, 0.3]],
            [[0.4, 0.9], [1.0, 1.0], [1.0, 1.0], [0.4, 0.3]],
        ]
    )
    torch.testing.assert_close(mask_result, expected_mask)
    for color in ("red", "green", "blue"):
        colored_mask = ImageStitch.execute(
            items=Members((Item("b", mask), Item("a", picture))),
            direction="down",
            **{**settings, "spacing_color": color},
        )["IMAGE"]
        expected_colored_mask = torch.tensor(
            [
                [[0.2, 0.7], [1 / 3, 1 / 3], [1 / 3, 1 / 3], [0.4, 0.3]],
                [[0.4, 0.9], [1 / 3, 1 / 3], [1 / 3, 1 / 3], [0.4, 0.3]],
            ]
        )
        torch.testing.assert_close(colored_mask, expected_colored_mask)
    torch.testing.assert_close(picture, original_picture, atol=0, rtol=0)
    torch.testing.assert_close(mask, original_mask, atol=0, rtol=0)


def test_stitch_growing_items_match_first_and_space_each_pair() -> None:
    first = torch.tensor([[[0.1, 0.2]]])
    picture = torch.tensor([[[[0.0, 0.3, 0.9, 1.0]]]])
    third = torch.tensor([[[0.6]], [[0.8]]])
    items = Members(
        (Item("item7", first), Item("item9", picture), Item("item10", None), Item("item12", third))
    )
    for direction, rows in (
        (
            "down",
            [
                [0.1, 0.2],
                [1.0, 1.0],
                [1.0, 1.0],
                [0.4, 0.4],
                [0.4, 0.4],
                [1.0, 1.0],
                [1.0, 1.0],
                [0.6, 0.6],
                [0.6, 0.6],
            ],
        ),
        (
            "up",
            [
                [0.6, 0.6],
                [0.6, 0.6],
                [1.0, 1.0],
                [1.0, 1.0],
                [0.4, 0.4],
                [0.4, 0.4],
                [1.0, 1.0],
                [1.0, 1.0],
                [0.1, 0.2],
            ],
        ),
    ):
        result = ImageStitch.execute(
            items=items,
            direction=direction,
            match_image_size=True,
            method="nearest-exact",
            spacing_width=2,
            spacing_color="white",
        )["IMAGE"]
        expected = torch.tensor(
            [rows, [[0.8 if value == 0.6 else value for value in row] for row in rows]]
        )
        torch.testing.assert_close(result, expected)
    single = ImageStitch.execute(
        items=Members((Item("item7", first), Item("item8", None))),
        direction="right",
        match_image_size=True,
        spacing_width=2,
        spacing_color="white",
    )["IMAGE"]
    torch.testing.assert_close(single, first)
    left = torch.tensor([0.1, 0.4]).reshape(2, 1, 1)
    right = torch.tensor([0.2, 0.6, 0.9]).reshape(3, 1, 1)
    for policy, expected in (
        ("repeat the last", [[0.1, 0.2], [0.4, 0.6], [0.4, 0.9]]),
        ("cycle", [[0.1, 0.2], [0.4, 0.6], [0.1, 0.9]]),
        ("stop at the shorter", [[0.1, 0.2], [0.4, 0.6]]),
    ):
        joined = ImageStitch.execute(
            items=Members((Item("a", left), Item("b", right))),
            direction="right",
            match_image_size=False,
            spacing_width=0,
            spacing_color="black",
            if_counts_differ=policy,
        )["IMAGE"]
        torch.testing.assert_close(joined[:, 0], torch.tensor(expected))


def test_imported_multi_preserves_filtered_pixels_without_truncating_inputs() -> None:
    first = torch.full((1, 2, 3, 3), 0.25)
    second = (torch.arange(360).reshape(2, 6, 10, 3) % 17).float() / 16
    filtered = torch.nn.functional.interpolate(
        second.movedim(-1, 1), size=(2, 3), mode="bicubic", align_corners=False, antialias=True
    ).movedim(1, -1)

    class Source(Node):
        @classmethod
        def define_schema(cls):
            return NodeSchema(
                "test.source",
                body=(
                    Output("first", TypeExpr.concrete(IMAGE_TYPE)),
                    Output("second", TypeExpr.concrete(IMAGE_TYPE)),
                ),
            )

        @classmethod
        def execute(cls):
            return cls.outputs(first=first, second=second)

    async def run_imports():
        nodes = (Source, ImageStitch)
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
        for count, missing in ((3, (2,)), (50, ()), (51, ())):
            graph = migrate_node_replacements(
                Graph(
                    {
                        "source": GraphNode("test.source"),
                        "concat": GraphNode(
                            "ImageConcatMulti",
                            {
                                "inputcount": count,
                                "direction": "right",
                                "match_image_size": True,
                                **{
                                    f"image_{i}": Link("source", "first" if i == 1 else "second")
                                    for i in range(1, count + 1)
                                    if i not in missing
                                },
                            },
                        ),
                    }
                ),
                schemas,
            )
            if count == 51:
                retained = graph.nodes["concat"]
                assert isinstance(retained, GraphNode)
                assert retained.node_type == "ImageConcatMulti"
                assert retained.inputs["inputcount"] == 51
                assert all(
                    retained.inputs[f"image_{i}"] == Link("source", "first" if i == 1 else "second")
                    for i in range(1, 52)
                )
                continue
            result = await engine.run(graph, ["concat"], cache_enabled=False)
            expected = torch.cat(
                [first.expand(2, -1, -1, -1)] + [filtered] * (count - 1 - len(missing)),
                dim=2,
            )
            torch.testing.assert_close(
                torch.as_tensor(result.outputs["concat"]["IMAGE"].resolve()),
                expected,
                atol=0,
                rtol=0,
            )

    asyncio.run(run_imports())


def test_image_noise_follows_its_seed_and_leaves_the_global_stream_alone() -> None:
    image = torch.linspace(0.2, 0.8, 2 * 4 * 4 * 3).reshape(2, 4, 4, 3)
    noise = torch.randn(image.size(), generator=torch.Generator().manual_seed(739))
    expected = torch.clip(image + 0.25 * noise, min=0.0, max=1.0)

    torch.manual_seed(7)
    before = torch.get_rng_state()
    result = ImageAddNoise.execute(image=image, seed=739, strength=0.25)["IMAGE"]

    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    assert torch.equal(torch.get_rng_state(), before)
