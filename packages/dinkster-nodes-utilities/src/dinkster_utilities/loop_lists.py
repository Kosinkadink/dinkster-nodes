"""Typed list construction and selection used by loop expansion."""

from collections.abc import Mapping

from dinkster_api.v1 import (
    ABSENT,
    CORE_INT,
    Formula,
    Group,
    Input,
    MirrorBinding,
    Node,
    NodeSchema,
    Numbered,
    Output,
    TypeExpr,
    Value,
    list_children,
)

from .list_utilities import ITEM_SELECTION_RULES

INT = TypeExpr.concrete(CORE_INT)
T = TypeExpr.variable("T")
LIST_T = TypeExpr.list_of(T)


class MakeList(Node):
    """Collect same-typed values as whole elements in document order."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.utilities.make_list",
            display_name="Create Nested List",
            category="list",
            body=(
                Group("items", value=Input("value", T), min_members=1, keys=Numbered("", start=0)),
                Output("list", LIST_T),
            ),
            input_values=True,
        )

    @classmethod
    def execute(cls, *, input_values: Mapping[str, Value]) -> Mapping[str, object]:
        # input_values holds the items in the run's member order, still encoded,
        # so the list carries each element whole across a process boundary.
        return cls.outputs(list=list(input_values.values()))


class ListElement(Node):
    """Select a typed child with Python index semantics."""

    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.utilities.list_element",
            display_name="List Element",
            category="list",
            derived={"first_index": Formula("index[0]")},
            mirror_bindings={
                "held_list": MirrorBinding("list", shape="list"),
                "held_index": MirrorBinding("index"),
            },
            body=(
                Input("list", LIST_T),
                Input("index", INT, default=0),
                Output("item", T, optional=True, mirror=Formula("held_list[held_index]")),
            ),
            validate=ITEM_SELECTION_RULES,
            input_values=True,
        )

    @classmethod
    def execute(cls, *, index: int, input_values: Mapping[str, Value]) -> Mapping[str, object]:
        children = list_children(input_values["list"])
        assert children is not None
        if not children:
            return cls.outputs(item=ABSENT)
        try:
            item = children[index]
        except IndexError:
            raise ValueError(f"index {index} out of range for a list of {len(children)}") from None
        return cls.outputs(item=item)
