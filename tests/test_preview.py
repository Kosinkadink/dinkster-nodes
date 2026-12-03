"""The Preview node passes on what it is given and tints a mask over a picture."""

from __future__ import annotations

import dataclasses

import torch
from dinkster_api.v1 import (
    ABSENT,
    IMAGE_TYPE,
    MASK_TYPE,
    MappingSource,
    ReplacementLink,
    ReplacementNode,
    Value,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link
from dinkster_schema import build_node_types, build_schemas, validate_replacement_references
from dinkster_text.text import ConvertToText
from dinkster_utilities import NODES, register_types
from dinkster_utilities.preview import Preview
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


def test_comfy_preview_nodes_import_onto_preview() -> None:
    preview = Preview.schema()
    converter = ConvertToText.schema()
    schemas = {preview.node_type: preview, converter.node_type: converter}
    assert validate_replacement_references(schemas) == ()
    rules = {rule.from_type: rule for rule in preview.replacements}
    assert set(rules) == {"PreviewImage", "MaskPreview", "PreviewAudio", "PreviewAny"}
    for source, source_input, source_output in (
        ("PreviewImage", "images", None),
        ("MaskPreview", "mask", "mask"),
        ("PreviewAudio", "audio", "AUDIO"),
    ):
        (case,) = rules[source].cases
        assert dict(case.inputs) == {"input": MappingSource.copy(source_input)}
        assert dict(case.outputs) == ({} if source_output is None else {"output": source_output})
        assert case.nodes is None
    (text,) = rules["PreviewAny"].cases
    assert dict(text.inputs) == {"input": MappingSource.copy("source")}
    assert dict(text.nodes or ()) == {"text": ReplacementNode("dinkster.text.convert_to_text")}
    assert text.links == (ReplacementLink("output", "text:value"),)
    assert dict(text.outputs) == {"text:text": "STRING"}
