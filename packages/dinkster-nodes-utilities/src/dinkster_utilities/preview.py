"""The Preview node: draws whatever is plugged into it."""

from __future__ import annotations

from collections.abc import Mapping

from dinkster_api.v1 import (
    IMAGE_TYPE,
    Formula,
    Input,
    MirrorBinding,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    Value,
)

_DRAWN_ON_A_PICTURE = ("MASK", "REGION", "POINTS")


class Preview(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        shown = TypeExpr.variable("shown")
        return NodeSchema(
            node_type="dinkster.utilities.preview",
            display_name="Preview",
            category="utilities",
            description="Shows whatever is plugged in, drawn as what it is.",
            mirror_bindings={
                "held": MirrorBinding("input"),
                "held_list": MirrorBinding("input", shape="list"),
            },
            body=(
                Input("input", shown),
                Input(
                    "background",
                    TypeExpr.concrete(IMAGE_TYPE),
                    required=False,
                    visible=Formula(
                        " or ".join(
                            f"linked_type(input) == '{kind}'" for kind in _DRAWN_ON_A_PICTURE
                        )
                    ),
                ),
                Output(
                    "value",
                    shown,
                    preview=True,
                    visible=False,
                    mirror=Formula("held if known(held) else held_list"),
                ),
            ),
            output_node=True,
            input_values=True,
            search_terms=(
                "preview",
                "preview image",
                "preview mask",
                "preview audio",
                "preview video",
                "preview as text",
                "preview any",
                "show",
                "view",
                "display",
                "inspect",
                "debug",
            ),
        )

    @classmethod
    def execute(cls, *, input_values: Mapping[str, Value]) -> Mapping[str, object]:
        return cls.outputs(value=input_values["input"])
