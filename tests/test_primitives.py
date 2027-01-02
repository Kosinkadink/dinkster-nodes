"""First-party primitive execution and portable color values across workers."""

from __future__ import annotations

import dinkster_api.v1 as api
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral
from dinkster_schema import build_node_types, build_schemas
from dinkster_utilities import NODES, register_types
from dinkster_values import (
    TypeRegistry,
    register_core_types,
)
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario


def test_color_registration_is_portable_and_idempotent() -> None:
    registry = TypeRegistry()
    api.register_inference_types(registry)
    api.register_inference_types(registry)
    for type_id, source in ((api.COLOR_TYPE, "#ff001280"),):
        spec = registry.spec(type_id)
        encoded = spec.encode(source)
        assert encoded.startswith(b"json:")
        decoded = spec.decode(encoded)
        assert decoded == source
        assert (
            registry.wrap(type_id, decoded).fingerprint
            == registry.wrap(type_id, source).fingerprint
        )


def test_first_party_primitives_execute_and_feed_preview() -> None:
    async def scenario() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        register_types(registry)
        schemas = build_schemas(NODES)
        engine = Engine(
            schemas=schemas,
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
        nodes["p"] = GraphNode("dinkster.utilities.preview", {"input": Link("i", "INT")})
        nodes["mount_copy"] = GraphNode(
            "dinkster.utilities.mount", {"value": Link("mount", "mount")}
        )
        result = await engine.run(Graph(nodes=nodes), list(nodes))
        for key, leaf, output, type_id, value in cases:
            known = schemas[f"dinkster.utilities.{leaf}"].outputs[0].known_value
            assert known is not None and known.input == "value"
            actual = result.outputs[key][output]
            assert actual.type_id == type_id
            assert actual.resolve() == value
        assert result.outputs["p"]["output"].type_id == "INT"
        assert result.outputs["p"]["output"].resolve() == 7
        assert result.outputs["mount_copy"]["mount"].type_id == api.MOUNT_TYPE
        assert result.outputs["mount_copy"]["mount"].resolve() == "render-37"

    run_scenario(scenario())
