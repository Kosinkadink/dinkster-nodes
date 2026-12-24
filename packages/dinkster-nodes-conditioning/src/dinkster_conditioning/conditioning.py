"""Native ComfyUI conditioning transform nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any, cast

from dinkster_api.v1 import (
    ComboWidget,
    Formula,
    Group,
    Input,
    InputFamilyMapping,
    Item,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    TypeExpr,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MASK as _MASK

_CATEGORY = "model/conditioning/transform"


def _number(
    name: str,
    type_: TypeExpr,
    default: float | int,
    minimum: float | int,
    maximum: float | int,
    step: float | int,
) -> Input:
    return Input(
        name,
        type_,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def _schema(
    node_type: str,
    display_name: str,
    inputs: tuple[Input, ...],
    *,
    search_terms: tuple[str, ...] = (),
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=_CATEGORY,
        body=(
            *inputs,
            Output("CONDITIONING", _CONDITIONING),
        ),
        search_terms=search_terms,
    )


def _combine_inputs(count: int) -> dict[str, InputFamilyMapping]:
    return {
        "conditionings": InputFamilyMapping.indexed(
            member_prefix="",
            member_first=1,
            member_input="conditioning",
            source_prefix="conditioning_",
            source_first=1,
            count=count,
        )
    }


def _multi_case(target: str, operation: str, count: int) -> ReplacementCase:
    nodes = {"count": ReplacementNode("dinkster.utilities.primitive_int")}
    inputs = {"count:value": MappingSource.constant(count)}
    links: list[ReplacementLink] = []
    if operation == "concat":
        target = "dinkster.conditioning.conditioning_concat"
        # Token concatenation is a left fold, unlike appending conditioning records.
        for i in range(2, count + 1):
            prefix = f"step{i}:" if i < count else ""
            if i < count:
                nodes[f"step{i}"] = ReplacementNode(target)
            if i == 2:
                inputs[prefix + "conditioning_to"] = MappingSource.copy("conditioning_1")
            else:
                links.append(
                    ReplacementLink(f"step{i - 1}:CONDITIONING", prefix + "conditioning_to")
                )
            inputs[prefix + "conditioning_from"] = MappingSource.copy(f"conditioning_{i}")
    return ReplacementCase.build(
        target,
        when=ReplacementPredicate.all_of(
            ReplacementPredicate.not_(ReplacementPredicate.input_connected("inputcount")),
            ReplacementPredicate.not_(ReplacementPredicate.input_connected("operation")),
            ReplacementPredicate.value_equals("inputcount", count),
            ReplacementPredicate.value_equals("operation", operation),
        ),
        nodes=nodes,
        inputs=inputs,
        links=tuple(links),
        input_families=_combine_inputs(count) if operation == "combine" else {},
        outputs={"CONDITIONING": "combined", "count:INT": "inputcount"},
    )


class ConditioningCombine(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.conditioning.conditioning_combine"
        names = ("conditioning_1", "conditioning_2")
        output = Output("CONDITIONING", _CONDITIONING, own_row=True)
        case = ReplacementCase.build(
            target, input_families=_combine_inputs(2), outputs={"CONDITIONING": "CONDITIONING"}
        )
        return NodeSchema(
            node_type=target,
            display_name="Conditioning (Combine)",
            category=_CATEGORY,
            search_terms=("ConditioningCombine", "Conditioning Combine"),
            body=(
                output,
                Group(
                    "conditionings",
                    value=Input("conditioning", _CONDITIONING),
                    keys=Numbered("", start=1),
                    grows="button",
                    min_members=2,
                    reorderable=True,
                    member_label=Formula('"conditioning " + str(index() + 1)'),
                    add_label="Add conditioning",
                    open_name=False,
                ),
            ),
            replacements=(
                *(
                    ReplacementRule(
                        source,
                        migration=ReplacementMigration(names),
                        source_body=(*(Input(name, _CONDITIONING) for name in names), output),
                        cases=(case,),
                    )
                    for source in ("ConditioningCombine", target)
                ),
                ReplacementRule(
                    "ConditioningMultiCombine",
                    migration=ReplacementMigration(
                        ("inputcount", "operation", *(f"conditioning_{i}" for i in range(1, 21)))
                    ),
                    source_body=(
                        _number("inputcount", _INT, 2, 2, 20, 1),
                        Input(
                            "operation",
                            _COMBO,
                            default="combine",
                            widget=ComboWidget(("combine", "concat")),
                        ),
                        *(
                            Input(f"conditioning_{i}", _CONDITIONING, required=i <= 2)
                            for i in range(1, 21)
                        ),
                        Output("combined", _CONDITIONING),
                        Output("inputcount", _INT),
                    ),
                    cases=tuple(
                        _multi_case(target, operation, count)
                        for operation in ("combine", "concat")
                        for count in range(2, 21)
                    )
                    + (ReplacementCase.build("ConditioningMultiCombine"),),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, conditionings: Members[Item]) -> Mapping[str, object]:
        return cls.outputs(
            CONDITIONING=[
                record for member in conditionings for record in cast(Sequence[Any], member.value)
            ]
        )


class ConditioningAverage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_average",
                "Conditioning (Average)",
                (
                    Input("conditioning_to", _CONDITIONING),
                    Input("conditioning_from", _CONDITIONING),
                    _number("conditioning_to_strength", _FLOAT, 1.0, 0.0, 1.0, 0.01),
                ),
            ),
            "ConditioningAverage",
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning_to: Sequence[Sequence[Any]],
        conditioning_from: Sequence[Sequence[Any]],
        conditioning_to_strength: float,
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        cond_from = conditioning_from[0][0]
        pooled_output_from = conditioning_from[0][1].get("pooled_output")
        result: list[list[Any]] = []
        for text, metadata in conditioning_to:
            pooled_output_to = metadata.get("pooled_output", pooled_output_from)
            source = cond_from[:, : text.shape[1]]
            if source.shape[1] < text.shape[1]:
                source = torch.cat(
                    (source, torch.zeros((1, text.shape[1] - source.shape[1], text.shape[2]))),
                    dim=1,
                )
            values = metadata.copy()
            if pooled_output_from is not None and pooled_output_to is not None:
                values["pooled_output"] = torch.mul(
                    pooled_output_to, conditioning_to_strength
                ) + torch.mul(pooled_output_from, 1.0 - conditioning_to_strength)
            elif pooled_output_from is not None:
                values["pooled_output"] = pooled_output_from
            result.append(
                [
                    torch.mul(text, conditioning_to_strength)
                    + torch.mul(source, 1.0 - conditioning_to_strength),
                    values,
                ]
            )
        return cls.outputs(CONDITIONING=result)


class ConditioningConcat(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_concat",
                "Conditioning (Concatenate)",
                (
                    Input("conditioning_to", _CONDITIONING),
                    Input("conditioning_from", _CONDITIONING),
                ),
                search_terms=("Conditioning (Concat)",),
            ),
            "ConditioningConcat",
        )

    @classmethod
    def execute(
        cls, *, conditioning_to: Sequence[Sequence[Any]], conditioning_from: Sequence[Sequence[Any]]
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        source = conditioning_from[0][0]
        return cls.outputs(
            CONDITIONING=[
                [torch.cat((text, source), 1), metadata.copy()]
                for text, metadata in conditioning_to
            ]
        )


class ConditioningMultiply(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_multiply",
                "Conditioning (Multiply)",
                (
                    Input("conditioning", _CONDITIONING),
                    _number("multiplier", _FLOAT, 1.0, -100.0, 100.0, 0.01),
                ),
            ),
            "ConditioningMultiply",
        )

    @classmethod
    def execute(
        cls, *, conditioning: Sequence[Sequence[Any]], multiplier: float
    ) -> Mapping[str, object]:
        result: list[list[Any]] = []
        for text, metadata in conditioning:
            values: dict[str, object] = {}
            pooled_output = metadata.get("pooled_output")
            if pooled_output is not None:
                values["pooled_output"] = pooled_output * multiplier
            result.extend(conditioning_set_values([[text * multiplier, metadata]], values))
        return cls.outputs(CONDITIONING=result)


class ConditioningSetArea(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_set_area",
                "Conditioning (Set Area)",
                (
                    Input("conditioning", _CONDITIONING),
                    _number("width", _INT, 64, 64, 16384, 8),
                    _number("height", _INT, 64, 64, 16384, 8),
                    _number("x", _INT, 0, 0, 16384, 8),
                    _number("y", _INT, 0, 0, 16384, 8),
                    _number("strength", _FLOAT, 1.0, 0.0, 10.0, 0.01),
                ),
            ),
            "ConditioningSetArea",
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning: Sequence[Sequence[Any]],
        width: int,
        height: int,
        x: int,
        y: int,
        strength: float,
    ) -> Mapping[str, object]:
        return cls.outputs(
            CONDITIONING=conditioning_set_values(
                conditioning,
                {
                    "area": (height // 8, width // 8, y // 8, x // 8),
                    "strength": strength,
                    "set_area_to_bounds": False,
                },
            )
        )


class ConditioningSetAreaPercentage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_set_area_percentage",
                "Conditioning (Set Area with Percentage)",
                (
                    Input("conditioning", _CONDITIONING),
                    _number("width", _FLOAT, 1.0, 0.0, 1.0, 0.01),
                    _number("height", _FLOAT, 1.0, 0.0, 1.0, 0.01),
                    _number("x", _FLOAT, 0.0, 0.0, 1.0, 0.01),
                    _number("y", _FLOAT, 0.0, 0.0, 1.0, 0.01),
                    _number("strength", _FLOAT, 1.0, 0.0, 10.0, 0.01),
                ),
            ),
            "ConditioningSetAreaPercentage",
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning: Sequence[Sequence[Any]],
        width: float,
        height: float,
        x: float,
        y: float,
        strength: float,
    ) -> Mapping[str, object]:
        return cls.outputs(
            CONDITIONING=conditioning_set_values(
                conditioning,
                {
                    "area": ("percentage", height, width, y, x),
                    "strength": strength,
                    "set_area_to_bounds": False,
                },
            )
        )


class ConditioningSetAreaPercentageVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_set_area_percentage_video",
                "Conditioning (Set Area with Percentage for Video)",
                (
                    Input("conditioning", _CONDITIONING),
                    _number("width", _FLOAT, 1.0, 0.0, 1.0, 0.01),
                    _number("height", _FLOAT, 1.0, 0.0, 1.0, 0.01),
                    _number("temporal", _FLOAT, 1.0, 0.0, 1.0, 0.01),
                    _number("x", _FLOAT, 0.0, 0.0, 1.0, 0.01),
                    _number("y", _FLOAT, 0.0, 0.0, 1.0, 0.01),
                    _number("z", _FLOAT, 0.0, 0.0, 1.0, 0.01),
                    _number("strength", _FLOAT, 1.0, 0.0, 10.0, 0.01),
                ),
            ),
            "ConditioningSetAreaPercentageVideo",
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning: Sequence[Sequence[Any]],
        width: float,
        height: float,
        temporal: float,
        x: float,
        y: float,
        z: float,
        strength: float,
    ) -> Mapping[str, object]:
        return cls.outputs(
            CONDITIONING=conditioning_set_values(
                conditioning,
                {
                    "area": ("percentage", temporal, height, width, z, y, x),
                    "strength": strength,
                    "set_area_to_bounds": False,
                },
            )
        )


class ConditioningSetAreaStrength(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_set_area_strength",
                "Conditioning (Set Area Strength)",
                (
                    Input("conditioning", _CONDITIONING),
                    _number("strength", _FLOAT, 1.0, 0.0, 10.0, 0.01),
                ),
            ),
            "ConditioningSetAreaStrength",
        )

    @classmethod
    def execute(
        cls, *, conditioning: Sequence[Sequence[Any]], strength: float
    ) -> Mapping[str, object]:
        return cls.outputs(
            CONDITIONING=conditioning_set_values(conditioning, {"strength": strength})
        )


class ConditioningSetMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_set_mask",
                "Conditioning (Set Mask)",
                (
                    Input("conditioning", _CONDITIONING),
                    Input("mask", _MASK),
                    _number("strength", _FLOAT, 1.0, 0.0, 10.0, 0.01),
                    Input("set_cond_area", _COMBO, widget=ComboWidget(("default", "mask bounds"))),
                ),
            ),
            "ConditioningSetMask",
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning: Sequence[Sequence[Any]],
        mask: Any,
        strength: float,
        set_cond_area: str,
    ) -> Mapping[str, object]:
        hooks = importlib.import_module("dinkster_inference.hooks")
        return cls.outputs(
            CONDITIONING=hooks.set_mask_for_conditioning(
                conditioning, materialize_image(mask), set_cond_area, strength
            )
        )


class ConditioningZeroOut(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_zero_out",
                "Conditioning Zero Out",
                (Input("conditioning", _CONDITIONING),),
            ),
            "ConditioningZeroOut",
        )

    @classmethod
    def execute(cls, *, conditioning: Sequence[Sequence[Any]]) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        result: list[list[Any]] = []
        for text, metadata in conditioning:
            values = metadata.copy()
            for key in (
                "pooled_output",
                "conditioning_lyrics",
                "conditioning_scale",
                "direct_context",
            ):
                value = values.get(key)
                if value is not None:
                    values[key] = torch.zeros_like(value)
            result.append([torch.zeros_like(text), values])
        return cls.outputs(CONDITIONING=result)


class ConditioningSetTimestepRange(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.conditioning.conditioning_set_timestep_range",
                "Conditioning Set Timestep Range",
                (
                    Input("conditioning", _CONDITIONING),
                    _number("start", _FLOAT, 0.0, 0.0, 1.0, 0.001),
                    _number("end", _FLOAT, 1.0, 0.0, 1.0, 0.001),
                ),
            ),
            "ConditioningSetTimestepRange",
        )

    @classmethod
    def execute(
        cls, *, conditioning: Sequence[Sequence[Any]], start: float, end: float
    ) -> Mapping[str, object]:
        hooks = importlib.import_module("dinkster_inference.hooks")
        return cls.outputs(
            CONDITIONING=hooks.set_timesteps_for_conditioning(conditioning, (start, end))
        )
