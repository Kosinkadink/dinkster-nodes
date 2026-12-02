"""First-party primitive execution and portable color values across workers."""

from __future__ import annotations

import dataclasses

import dinkster_api.v1 as api
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine, Invocation
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral
from dinkster_schema import build_node_types, build_schemas
from dinkster_utilities import NODES, register_types
from dinkster_utilities.utilities import PreviewAny
from dinkster_values import (
    EncodedPayload,
    TypeRegistry,
    make_list_value,
    register_core_types,
)
from dinkster_values.model import PyObjPayload
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario


def test_color_registration_is_portable_and_idempotent() -> None:
    registry = TypeRegistry()
    api.register_inference_types(registry)
    api.register_inference_types(registry)
    assert (api.COLOR_TYPE, api.COLORS_TYPE) == (
        "COLOR",
        "COLORS",
    )
    for type_id, source in (
        (api.COLOR_TYPE, "#ff001280"),
        (api.COLORS_TYPE, []),
        (api.COLORS_TYPE, ["blue", "#00ff00", "blue"]),
    ):
        spec = registry.spec(type_id)
        encoded = spec.encode(source)
        assert encoded.startswith(b"json:")
        decoded = spec.decode(encoded)
        assert decoded == source
        assert (
            registry.wrap(type_id, decoded).fingerprint
            == registry.wrap(type_id, source).fingerprint
        )
    assert (
        registry.wrap(api.COLORS_TYPE, ["red", "blue"]).fingerprint
        != registry.wrap(api.COLORS_TYPE, ["blue", "red"]).fingerprint
    )


def test_first_party_primitives_execute_and_feed_preview() -> None:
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
        cases = (
            ("i", "primitive_int", "INT", "INT", 7),
            ("f", "primitive_float", "FLOAT", "FLOAT", 0.25),
            ("s", "primitive_string", "STRING", "STRING", "hello"),
            ("m", "primitive_string", "STRING", "STRING", "a\nb"),
            ("b", "primitive_boolean", "BOOLEAN", "BOOLEAN", True),
            ("c", "primitive_choice", "COMBO", "COMBO", "Detailed"),
            ("g", "primitive", "value", "FLOAT", 0.5),
            ("k", "primitive", "value", api.COLOR_TYPE, "#3366cc80"),
            ("mount", "mount", "mount", api.MOUNT_TYPE, "render-37"),
            ("default_mount", "mount", "mount", api.MOUNT_TYPE, None),
        )
        nodes = {
            key: GraphNode(
                f"dinkster.utilities.{leaf}",
                {"value": TypedLiteral(type_id, value) if leaf == "primitive" else value},
            )
            for key, leaf, _output, type_id, value in cases
        }
        nodes["p"] = GraphNode("dinkster.utilities.preview_any", {"source": Link("i", "INT")})
        nodes["mount_copy"] = GraphNode(
            "dinkster.utilities.mount", {"value": Link("mount", "mount")}
        )
        result = await engine.run(Graph(nodes=nodes), list(nodes))
        for key, _leaf, output, type_id, value in cases:
            actual = result.outputs[key][output]
            assert actual.type_id == type_id
            assert actual.resolve() == value
        assert result.outputs["p"]["STRING"].resolve() == "7"
        assert result.outputs["p"]["source"].type_id == "INT"
        assert result.outputs["p"]["source"].resolve() == 7
        assert result.outputs["mount_copy"]["mount"].type_id == api.MOUNT_TYPE
        assert result.outputs["mount_copy"]["mount"].resolve() == "render-37"

    run_scenario(scenario())


def test_preview_text_formats_like_comfy_preview_any() -> None:
    registry = TypeRegistry()
    register_core_types(registry)
    donor = registry.wrap("STRING", "x")
    for source, text in (
        (None, "None"),
        ("already text", "already text"),
        (7, "7"),
        (0.5, "0.5"),
        (True, "True"),
        ({"a": 1}, '{\n    "a": 1\n}'),
        ([1, 2], "[\n    1,\n    2\n]"),
    ):
        envelope = dataclasses.replace(donor, payload=PyObjPayload(source))
        result = PreviewAny.execute(input_values={"source": envelope})
        assert result["STRING"] == text and result["source"] is envelope

    class OnlyStr:
        def __str__(self) -> str:
            return "stringified"

    source = OnlyStr()
    envelope = dataclasses.replace(donor, payload=PyObjPayload(source))
    result = PreviewAny.execute(input_values={"source": envelope})
    assert result["STRING"] == "stringified" and result["source"] is envelope

    class Hostile:
        def __str__(self) -> str:
            raise RuntimeError("no")

    source = Hostile()
    envelope = dataclasses.replace(donor, payload=PyObjPayload(source))
    result = PreviewAny.execute(input_values={"source": envelope})
    assert result["STRING"] == "source exists, but could not be serialized."
    assert result["source"] is envelope


def test_preview_text_passes_unregistered_values_through() -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        worker = InProcessWorker(build_node_types((PreviewAny,)), registry)
        donor = registry.wrap("STRING", "x")
        image = dataclasses.replace(
            donor,
            type_id="IMAGE",
            payload=EncodedPayload(type_id="IMAGE", data=b"\x00", decoder=None),
        )
        schema = PreviewAny.schema()
        for source, text in (
            (image, "This input cannot be displayed as text (IMAGE)."),
            (
                make_list_value("IMAGE", (image, image)),
                "This input cannot be displayed as text (list<IMAGE>).",
            ),
        ):
            result = await worker.invoke(
                Invocation(
                    invocation_id=source.type_id,
                    node_id="p",
                    node_type=schema.node_type,
                    inputs={"source": source},
                    effective_schema=schema,
                )
            )
            assert result.error is None
            assert result.outputs is not None
            assert result.outputs["STRING"].resolve() == text
            assert result.outputs["source"].type_id == source.type_id
            assert result.outputs["source"].fingerprint == source.fingerprint

    run_scenario(scenario())
