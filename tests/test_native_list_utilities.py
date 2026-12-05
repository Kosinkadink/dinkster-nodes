"""Public list-node ordering, indexing, and schema contracts."""

from __future__ import annotations

import pytest
from dinkster_api.v1 import (
    Group,
    Input,
    Item,
    Members,
    NodeSchema,
    Numbered,
    Output,
    TypeExpr,
    TypeRegistry,
    schema_from_wire,
    schema_to_wire,
)
from dinkster_caches import MemoryLRUCache
from dinkster_engine import Engine
from dinkster_graph import Graph, GraphNode, Link, TypedLiteral, validate
from dinkster_schema import bind_type_variables, build_node_types, build_schemas
from dinkster_utilities.list_utilities import CreateList, GetItemFromList, ListLength
from dinkster_utilities.loop_lists import ListElement
from dinkster_utilities.primitive import PrimitiveInt
from dinkster_values import is_absent, register_core_types
from dinkster_workers import InProcessWorker

from tests.async_scenarios import run_scenario


def test_list_nodes_preserve_member_order_and_nested_items() -> None:
    registry = TypeRegistry()
    register_core_types(registry)
    first = registry.wrap("STRING", "first")
    nested = registry.wrap("list<*>", [registry.wrap("STRING", "nested"), registry.wrap("INT", 13)])
    number = registry.wrap("INT", 7)
    registry.register("OPAQUE")
    opaque = registry.wrap("OPAQUE", [2, 5])
    value = CreateList.execute(
        inputs=Members(
            Item(key, value)
            for key, value in (
                ("input2", ["first", ["nested", 13]]),
                ("input0", []),
                ("input1", 7),
                ("input3", [2, 5]),
            )
        ),
        input_values={
            "inputs.input2": registry.wrap("list<*>", [first, nested]),
            "inputs.input0": registry.wrap("list<STRING>", []),
            "inputs.input1": number,
            "inputs.input3": opaque,
        },
    )
    assert value == {"list": [first, nested, number, opaque]}
    items = value["list"]
    envelope = registry.wrap("list<*>", items)
    assert GetItemFromList.execute(
        list=envelope.resolve(),
        index=-3,
        input_values={"list": envelope, "index": registry.wrap("INT", -3)},
    ) == {"item": nested}
    assert GetItemFromList.execute(
        list=envelope.resolve(),
        index=0,
        input_values={"list": envelope, "index": registry.wrap("INT", 0)},
    ) == {"item": first}
    with pytest.raises(IndexError):
        GetItemFromList.execute(
            list=envelope.resolve(),
            index=4,
            input_values={"list": envelope, "index": registry.wrap("INT", 4)},
        )


def test_list_schemas_roundtrip_without_collapsing_list_types() -> None:
    for node in (CreateList, GetItemFromList):
        schema = node.schema()
        assert schema_from_wire(schema_to_wire(schema)) == schema
    group, create_output = CreateList.schema().body
    assert isinstance(group, Group) and isinstance(create_output, Output)
    assert (group.id, group.keys, group.min_members, group.max_members) == (
        "inputs",
        Numbered("input", start=0),
        1,
        None,
    )
    assert group.optional_after_minimum
    assert isinstance(group.value, Input) and group.value.accepts_list
    _, index, item_output = GetItemFromList.schema().body
    assert isinstance(index, Input) and isinstance(item_output, Output)
    assert index.default == 0
    assert index.accepts_list
    assert create_output.type == TypeExpr.list_of(TypeExpr.variable("T"))
    assert item_output.type == TypeExpr.wildcard()


def test_native_list_nodes_execute_scalar_and_list_envelopes_without_wrappers() -> None:
    async def run() -> None:
        registry = TypeRegistry()
        register_core_types(registry)
        nodes = (CreateList, GetItemFromList, ListElement, ListLength, PrimitiveInt)
        schemas = build_schemas(nodes)
        engine = Engine(
            schemas=schemas,
            registry=registry,
            worker=InProcessWorker(build_node_types(nodes), registry),
            cache=MemoryLRUCache(),
        )
        graph = Graph(
            nodes={
                "items": GraphNode(
                    "dinkster.utilities.create_list",
                    {
                        "inputs.input2": TypedLiteral("INT", 5),
                        "inputs.input0": TypedLiteral("list<INT>", [7, 13]),
                        "inputs.input1": TypedLiteral("list<INT>", []),
                    },
                ),
                "selected": GraphNode(
                    "dinkster.utilities.get_item_from_list",
                    {
                        "list": Link("items", "list"),
                        "index": TypedLiteral("list<INT>", [-1, 0]),
                    },
                ),
                "indices": GraphNode(
                    "dinkster.utilities.create_list",
                    {"inputs.input0": TypedLiteral("list<INT>", [-2, 0])},
                ),
                "linked": GraphNode(
                    "dinkster.utilities.get_item_from_list",
                    {"list": Link("items", "list"), "index": Link("indices", "list")},
                ),
                "scalar": GraphNode(
                    "dinkster.utilities.get_item_from_list",
                    {
                        "list": TypedLiteral("STRING", "singleton"),
                        "index": 0,
                    },
                ),
                "length": GraphNode(
                    "dinkster.utilities.list_length", {"list": Link("items", "list")}
                ),
                "empty_length": GraphNode(
                    "dinkster.utilities.list_length", {"list": TypedLiteral("list<INT>", [])}
                ),
                "one_length": GraphNode(
                    "dinkster.utilities.list_length", {"list": TypedLiteral("list<INT>", [4])}
                ),
            }
        )
        result = await engine.run(
            graph, ["items", "selected", "linked", "scalar", "length", "empty_length", "one_length"]
        )
        assert [
            result.outputs[name]["length"].resolve()
            for name in ("empty_length", "one_length", "length")
        ] == [0, 1, 3]
        assert result.outputs["items"]["list"].type_id == "list<INT>"
        assert result.outputs["items"]["list"].resolve() == [5, 7, 13]
        assert result.outputs["selected"]["item"].type_id == "INT"
        assert result.outputs["selected"]["item"].resolve() == 13
        assert result.outputs["linked"]["item"].resolve() == 7
        assert result.outputs["scalar"]["item"].resolve() == "singleton"
        for node_type in (GetItemFromList.schema().node_type, ListElement.schema().node_type):
            for index in (0, 7, -5):
                empty = Graph(
                    {
                        "selected": GraphNode(
                            node_type,
                            {"list": TypedLiteral("list<INT>", []), "index": index},
                        ),
                        "consumer": GraphNode(
                            "dinkster.utilities.primitive_int",
                            {"value": Link("selected", "item")},
                        ),
                        "independent": GraphNode(
                            "dinkster.utilities.primitive_int", {"value": 203}
                        ),
                    }
                )
                for _ in range(2):
                    empty_result = await engine.run(empty, ["selected", "consumer", "independent"])
                    assert is_absent(empty_result.outputs["selected"]["item"])
                    assert empty_result.skipped == ("consumer",)
                    assert empty_result.outputs["independent"]["INT"].resolve() == 203
                    assert empty.nodes["selected"].inputs["index"] == index
        rejected = Graph(
            nodes={
                "plain": GraphNode(
                    "dinkster.utilities.primitive_int", {"value": TypedLiteral("list<INT>", [2])}
                ),
                "not_list": GraphNode("dinkster.utilities.list_length", {"list": 4}),
            }
        )
        assert any(d.severity == "error" for d in validate(rejected, schemas, ["plain"]))
        assert any(d.severity == "error" for d in validate(rejected, schemas, ["not_list"]))

    run_scenario(run())


def test_whole_list_admission_binds_the_declared_element_type() -> None:
    assert bind_type_variables(
        [Input("item", TypeExpr.variable("T"), accepts_list=True)],
        {"item": "list<INT>"},
    ) == {"T": TypeExpr.concrete("INT")}


def test_item_selection_warns_only_for_known_empty_lists_and_outside_indices() -> None:
    items = TypeExpr.list_of(TypeExpr.concrete("INT"))
    for node in (GetItemFromList, ListElement):
        schemas = {
            node.schema().node_type: node.schema(),
            "known": NodeSchema("known", body=(Output("items", items, list_count=4),)),
            "unknown": NodeSchema("unknown", body=(Output("items", items),)),
        }
        cases = (
            (TypedLiteral("list<INT>", []), 0, "The list is empty. This node gives nothing."),
            (TypedLiteral("list<INT>", []), 7, "The list is empty. This node gives nothing."),
            (TypedLiteral("list<INT>", []), -5, "The list is empty. This node gives nothing."),
            (Link("source", "items"), 4, "The index is outside the list."),
            (Link("source", "items"), -5, "The index is outside the list."),
            (Link("source", "items"), 3, None),
            (Link("source", "items"), -4, None),
            (Link("source", "items"), -1, None),
        )
        for source, scalar_index, message in cases:
            indices: tuple[int | TypedLiteral, ...] = (scalar_index,)
            if node is GetItemFromList:
                indices += (TypedLiteral("list<INT>", [scalar_index, 7]),)
            for index in indices:
                graph = Graph(
                    {
                        "source": GraphNode("known"),
                        "selected": GraphNode(
                            node.schema().node_type, {"list": source, "index": index}
                        ),
                    }
                )
                diagnostics = [
                    d
                    for d in validate(graph, schemas, ["selected"])
                    if d.code != "typed-literal-on-concrete"
                ]
                assert [(d.severity, d.message.split(": ", 1)[-1]) for d in diagnostics] == (
                    [("warning", message)] if message is not None else []
                )
                if isinstance(source, Link):
                    unknown = Graph({**graph.nodes, "source": GraphNode("unknown")})
                    assert not any(
                        d.code != "typed-literal-on-concrete"
                        for d in validate(unknown, schemas, ["selected"])
                    )
