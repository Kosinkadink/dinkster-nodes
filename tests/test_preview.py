"""The Preview node passes on what it is given and tints a mask over a picture."""

from __future__ import annotations

import dataclasses

import torch
from dinkster_api.v1 import ABSENT, IMAGE_TYPE, MASK_TYPE, Value
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_schema import build_node_types, build_schemas, validate_replacement_references
from dinkster_utilities import NODES, register_types
from dinkster_utilities.preview import Preview
from dinkster_utilities.text.text import ConvertToText
from dinkster_values import TypeRegistry, register_core_types
from dinkster_values.model import PyObjPayload
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario


def _held(type_id: str, obj: object) -> Value:
    registry = TypeRegistry()
    register_core_types(registry)
    return dataclasses.replace(
        registry.wrap("STRING", "x"), type_id=type_id, payload=PyObjPayload(obj)
    )


def test_preview_passes_on_what_it_is_given_unchanged() -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        engine = Engine(
            schemas=build_schemas(NODES),
            registry=registry,
            worker=InProcessWorker(build_node_types(NODES), registry),
            cache=MemoryLRUCache(),
        )
        nodes = {
            "i": GraphNode("dinkster.utilities.primitive_int", {"value": 7}),
            "s": GraphNode("dinkster.utilities.primitive_string", {"value": "a\nb"}),
            "pi": GraphNode("dinkster.utilities.preview", {"input": Link("i", "INT")}),
            "ps": GraphNode("dinkster.utilities.preview", {"input": Link("s", "STRING")}),
        }
        result = await engine.run(Graph(nodes=nodes), list(nodes))
        for preview, source, output in (("pi", "i", "INT"), ("ps", "s", "STRING")):
            passed = result.outputs[preview]["output"]
            assert passed.type_id == output
            assert passed.fingerprint == result.outputs[source][output].fingerprint
            assert result.outputs[preview]["drawn"].type_id == "core.absent"

    run_scenario(scenario())


def test_a_mask_is_drawn_as_a_red_tint_at_half_strength_over_each_picture() -> None:
    mask = torch.tensor([[[0.0, 1.0], [0.5, 0.25]]])
    pictures = torch.stack((torch.zeros((2, 2, 3)), torch.full((2, 2, 3), 0.2)))
    result = Preview.execute(
        input_values={"input": _held(MASK_TYPE, mask), "background": _held(IMAGE_TYPE, pictures)}
    )
    drawn = result["drawn"]
    assert isinstance(drawn, torch.Tensor)
    alpha = torch.tensor([[0.0, 0.5], [0.25, 0.125]])
    # One mask tints both pictures; red rises by alpha, every channel keeps 1 - alpha.
    torch.testing.assert_close(drawn[0, ..., 0], alpha)
    torch.testing.assert_close(drawn[0, ..., 1:], torch.zeros((2, 2, 2)))
    torch.testing.assert_close(drawn[1, ..., 0], 0.2 * (1 - alpha) + alpha)
    torch.testing.assert_close(drawn[1, ..., 1], 0.2 * (1 - alpha))
    passed = result["output"]
    assert isinstance(passed, Value) and passed.type_id == MASK_TYPE


def test_nothing_is_drawn_for_a_picture_or_a_mask_without_background() -> None:
    pictures = torch.zeros((1, 2, 2, 3))
    with_background = Preview.execute(
        input_values={
            "input": _held(IMAGE_TYPE, pictures),
            "background": _held(IMAGE_TYPE, pictures),
        }
    )
    assert with_background["drawn"] is ABSENT
    alone = Preview.execute(input_values={"input": _held(MASK_TYPE, torch.zeros((1, 2, 2)))})
    assert alone["drawn"] is ABSENT


def test_regions_pass_their_background_on_unchanged_for_the_editor_to_draw_on() -> None:
    pictures = torch.full((1, 2, 2, 3), 0.3)
    result = Preview.execute(
        input_values={"input": _held("REGION", object()), "background": _held(IMAGE_TYPE, pictures)}
    )
    assert result["drawn"] is pictures
    assert Preview.execute(input_values={"input": _held("REGION", object())})["drawn"] is ABSENT


def test_comfy_preview_nodes_open_as_preview_and_keep_their_downstream_wires() -> None:
    async def scenario() -> None:
        nodes = (*NODES, ConvertToText)
        schemas = build_schemas(nodes)
        assert validate_replacement_references(schemas) == ()
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        source = Link("i", "INT")
        graph = migrate_node_replacements(
            Graph(
                {
                    "i": GraphNode("dinkster.utilities.primitive_int", {"value": 7}),
                    "image": GraphNode("PreviewImage", {"images": source}),
                    "mask": GraphNode("MaskPreview", {"mask": source}),
                    "audio": GraphNode("PreviewAudio", {"audio": source}),
                    "any": GraphNode("PreviewAny", {"source": source}),
                    "after_image": GraphNode(
                        "dinkster.utilities.primitive_int", {"value": Link("image", "images")}
                    ),
                    "after_mask": GraphNode(
                        "dinkster.utilities.primitive_int", {"value": Link("mask", "mask")}
                    ),
                    "after_audio": GraphNode(
                        "dinkster.utilities.primitive_int", {"value": Link("audio", "audio")}
                    ),
                    "as_text": GraphNode(
                        "dinkster.utilities.primitive_string", {"value": Link("any", "STRING")}
                    ),
                }
            ),
            schemas,
        )
        for preview in ("image", "mask", "audio", "any"):
            opened = graph.nodes[preview]
            assert isinstance(opened, GraphNode)
            assert opened.node_type == "dinkster.utilities.preview"
            assert opened.inputs == {"input": source}
        wanted = ["after_image", "after_mask", "after_audio", "as_text", "image"]
        result = await engine.run(graph, wanted)
        for after in ("after_image", "after_mask", "after_audio"):
            assert result.outputs[after]["INT"].resolve() == 7
        assert result.outputs["as_text"]["STRING"].resolve() == "7"
        assert result.outputs["image"]["output"].resolve() == 7

    run_scenario(scenario())
