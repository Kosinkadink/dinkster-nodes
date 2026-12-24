"""Native list construction and indexing nodes."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

from dinkster_api.v1 import (
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    Formula,
    Group,
    HostRoleSpec,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    MirrorBinding,
    Node,
    NodeSchema,
    Numbered,
    Output,
    OutputListCount,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    TypeExpr,
    Value,
    list_children,
    member_id,
    with_identity_replacement,
)

_ITEM = TypeExpr.wildcard()
_JOINED = TypeExpr.variable("T")


def _execution_items(value: Value) -> tuple[Value, ...]:
    if TypeExpr.runtime_cardinality(value.type_id) != "list":
        return (value,)
    children = list_children(value)
    assert children is not None
    return children


class CreateList(Node):
    """Join values and lists of one type into one flat list.

    A single value adds one item; a list adds its items in order. ComfyUI's
    CreateList joins the same way, so its family names are kept and it imports
    as this node.
    """

    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.utilities.create_list",
            display_name="Create List",
            category="utilities",
            host_role=HostRoleSpec("make-list", {"items": "inputs", "list": "list"}),
            mirror_bindings={"held": MirrorBinding("inputs", shape="list", members=True)},
            body=(
                Output(
                    "list",
                    TypeExpr.list_of(_JOINED),
                    mirror=Formula("held"),
                    list_count=OutputListCount(input="input", group="inputs"),
                    own_row=True,
                ),
                Group(
                    "inputs",
                    value=Input("input", _JOINED, accepts_list=True),
                    min_members=1,
                    optional_after_minimum=True,
                    keys=Numbered("input", start=0),
                ),
            ),
            search_terms=(
                "Image Iterator",
                "Text Iterator",
                "Iterator",
                "flatten",
                "combine",
                "merge",
                "concat",
            ),
            input_values=True,
        )
        schema = with_identity_replacement(schema, "CreateList")
        string = TypeExpr.concrete(CORE_STRING)
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "ImageTensorList",
                    migration=ReplacementMigration(("image1", "image2")),
                    source_body=(
                        Input("image1", TypeExpr.concrete(IMAGE_TYPE), accepts_list=True),
                        Input("image2", TypeExpr.concrete(IMAGE_TYPE), accepts_list=True),
                        Output("IMAGE", TypeExpr.list_of(TypeExpr.concrete(IMAGE_TYPE))),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            input_families={
                                "inputs": InputFamilyMapping.from_members(
                                    *(
                                        InputFamilyMember.build(
                                            f"input{index}",
                                            inputs={"input": MappingSource.link(name)},
                                        )
                                        for index, name in enumerate(("image1", "image2"))
                                    )
                                ),
                            },
                            outputs={"list": "IMAGE"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "AppendStringsToList",
                    migration=ReplacementMigration(("string1", "string2")),
                    source_body=(
                        Input("string1", string, accepts_list=True, pin_first=True),
                        Input("string2", string, accepts_list=True, pin_first=True),
                        Output("STRING", TypeExpr.list_of(string)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            input_families={
                                "inputs": InputFamilyMapping.from_members(
                                    *(
                                        InputFamilyMember.build(
                                            f"input{index}",
                                            inputs={"input": MappingSource.link(name)},
                                        )
                                        for index, name in enumerate(("string1", "string2"))
                                    )
                                ),
                            },
                            outputs={"list": "STRING"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls, *, inputs: Members[Item], input_values: Mapping[str, Value]
    ) -> Mapping[str, object]:
        items: list[Value] = []
        for member in inputs:
            items.extend(_execution_items(input_values[member_id("inputs", member.key)]))
        return cls.outputs(list=items)


class ListLength(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.utilities.list_length",
            display_name="List Length",
            category="utilities",
            body=(
                Input("list", TypeExpr.list_of(_ITEM)),
                Output("length", TypeExpr.concrete(CORE_INT)),
            ),
            search_terms=("count", "size"),
            input_values=True,
        )

    @classmethod
    def execute(cls, *, list: object, input_values: Mapping[str, Value]) -> Mapping[str, object]:
        children = list_children(input_values["list"])
        assert children is not None
        return cls.outputs(length=len(children))


class GetItemFromList(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.utilities.get_item_from_list",
            display_name="Get Item from List",
            category="utilities",
            host_role=HostRoleSpec("get-item", {"list": "list", "item": "item", "index": "index"}),
            mirror_bindings={
                "held_list": MirrorBinding("list", shape="list"),
                "held_scalar": MirrorBinding("list"),
                "held_index": MirrorBinding("index"),
                "held_indexes": MirrorBinding("index", shape="list"),
            },
            body=(
                Input("list", _ITEM),
                Input(
                    "index",
                    TypeExpr.concrete(CORE_INT),
                    default=0,
                    accepts_list=True,
                ),
                Output(
                    "item",
                    _ITEM,
                    label="*",
                    mirror=Formula(
                        "(held_list if known(held_list) else [held_scalar])"
                        "[held_index if known(held_index) else held_indexes[0]]"
                    ),
                ),
            ),
            input_values=True,
        )
        return with_identity_replacement(schema, "GetItemFromList")

    @classmethod
    def execute(
        cls, *, list: object, index: object, input_values: Mapping[str, Value]
    ) -> Mapping[str, object]:
        selected_index = _execution_items(input_values["index"])[0]
        if selected_index.type_id != CORE_INT:
            raise TypeError("index requires an INT or a list of INT values")
        children = _execution_items(input_values["list"])
        return cls.outputs(item=children[cast("int", selected_index.resolve())])
