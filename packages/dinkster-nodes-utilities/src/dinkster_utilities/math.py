"""Math expressions evaluated with the core node's bounded function table."""

from __future__ import annotations

import importlib
import math
import string
import sys
from collections.abc import Callable, Mapping
from dataclasses import replace
from itertools import product
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    MirrorSpec,
    MirrorTolerance,
    Named,
    Node,
    NodeSchema,
    Output,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    StringWidget,
    TextCompletionItem,
    TextCompletions,
    TypeExpr,
    with_identity_replacement,
)

from .loop_imports import comfy_loop_import, tensor_loop_import

simple_eval = cast("Callable[..., object]", importlib.import_module("simpleeval").simple_eval)

MAX_EXPONENT = 4000


def _variadic_sum(*args: Any) -> Any:
    if len(args) == 1 and hasattr(args[0], "__iter__"):
        return sum(args[0])
    return sum(args)


def _safe_pow(base: Any, exp: Any) -> Any:
    if abs(exp) > MAX_EXPONENT:
        raise ValueError(f"Exponent {exp} exceeds maximum allowed ({MAX_EXPONENT})")
    return cast("Any", pow(base, exp))


MATH_FUNCTIONS = {
    "sum": _variadic_sum,
    "min": min,
    "max": max,
    "abs": abs,
    "round": round,
    "pow": _safe_pow,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "int": int,
    "float": float,
}


class ComfyMathExpression(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.utilities.math_expression",
            display_name="Math Expression",
            category="utilities",
            replacements=(
                ReplacementRule(
                    "SimpleCalculatorKJ",
                    source_body=(
                        Input(
                            "expression",
                            TypeExpr.concrete(CORE_STRING),
                            default="a + b",
                            widget=StringWidget(multiline=True),
                        ),
                        Group(
                            "variables",
                            value=Input(
                                "var",
                                TypeExpr.union(CORE_INT, CORE_FLOAT, CORE_BOOLEAN),
                                pin_first=True,
                                required=False,
                            ),
                            min_members=2,
                            optional_after_minimum=True,
                            keys=Named(tuple("abcdefghijk")),
                        ),
                        Output("FLOAT", TypeExpr.concrete(CORE_FLOAT)),
                        Output("INT", TypeExpr.concrete(CORE_INT)),
                        Output("BOOLEAN", TypeExpr.concrete(CORE_BOOLEAN)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.utilities.math_expression",
                            when=ReplacementPredicate.not_(
                                ReplacementPredicate.any_of(
                                    *(
                                        ReplacementPredicate.input_connected(f"variables.{key}")
                                        for key in "abcdefghijk"
                                    )
                                )
                            ),
                            nodes={
                                "zero": ReplacementNode.build("dinkster.utilities.primitive_int")
                            },
                            inputs={
                                "expression": MappingSource.copy("expression"),
                                "zero:value": MappingSource.constant(0),
                            },
                            input_families={
                                "values": InputFamilyMapping.from_members(
                                    InputFamilyMember.build("a", inputs={})
                                ),
                            },
                            links=(ReplacementLink("zero:INT", "values.a"),),
                            outputs={"FLOAT": "FLOAT", "INT": "INT", "BOOL": "BOOLEAN"},
                            warning="The expression may use different functions or operations.",
                        ),
                        ReplacementCase.build(
                            "dinkster.utilities.math_expression",
                            inputs={"expression": MappingSource.copy("expression")},
                            input_families={
                                "values": InputFamilyMapping.copy(
                                    "variables",
                                    inputs={"value": MappingSource.link("var")},
                                    source_template=("var",),
                                ),
                            },
                            outputs={"FLOAT": "FLOAT", "INT": "INT", "BOOL": "BOOLEAN"},
                            warning="The expression may use different functions or operations.",
                        ),
                    ),
                ),
                ReplacementRule(
                    "_IntOperations",
                    migration=ReplacementMigration(("a", "b", "operation")),
                    source_body=(
                        Input("a", TypeExpr.concrete(CORE_INT), default=0),
                        Input("b", TypeExpr.concrete(CORE_INT), default=0),
                        Input("operation", TypeExpr.concrete(CORE_STRING), default="add"),
                        Output("INT", TypeExpr.concrete(CORE_INT)),
                        Output("BOOLEAN", TypeExpr.concrete(CORE_BOOLEAN)),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            "dinkster.utilities.math_expression",
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.value_equals("operation", operation),
                                *(
                                    ReplacementPredicate.input_connected(key)
                                    if wired
                                    else ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected(key)
                                    )
                                    for key, wired in zip(("a", "b"), connected, strict=True)
                                ),
                            ),
                            nodes={
                                key: ReplacementNode.build("dinkster.utilities.primitive_int")
                                for key, wired in zip(("a", "b"), connected, strict=True)
                                if not wired
                            },
                            inputs={
                                "expression": MappingSource.constant(expression),
                                **{
                                    f"{key}:value": MappingSource.copy(key)
                                    for key, wired in zip(("a", "b"), connected, strict=True)
                                    if not wired
                                },
                            },
                            input_families={
                                "values": InputFamilyMapping.from_members(
                                    *(
                                        InputFamilyMember.build(
                                            key,
                                            inputs={"value": MappingSource.link(key)}
                                            if wired
                                            else {},
                                        )
                                        for key, wired in zip(("a", "b"), connected, strict=True)
                                    )
                                )
                            },
                            links=tuple(
                                ReplacementLink(f"{key}:INT", f"values.{key}")
                                for key, wired in zip(("a", "b"), connected, strict=True)
                                if not wired
                            ),
                            outputs={"INT": "INT", "BOOL": "BOOLEAN"},
                        )
                        for operation, expression in (
                            ("add", "a + b"),
                            ("subtract", "a - b"),
                            ("multiply", "a * b"),
                            ("divide", "a // b if b else 0"),
                            ("modulo", "a % b if b else 0"),
                            ("power", "a ** b"),
                            *((op, f"a {op} b") for op in ("==", "!=", "<", ">", "<=", ">=")),
                        )
                        for connected in product((False, True), repeat=2)
                    )
                    + (ReplacementCase.build("_IntOperations"),),
                ),
            ),
            import_rules=(comfy_loop_import(), tensor_loop_import()),
            mirror=MirrorSpec(
                kind="expression",
                # Grammar 2 matches CPython 3.14's compensated float/int sum.
                # Grammar 3 abstains on float sums without that runtime contract.
                grammar_version=2
                if sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 14)
                else 3,
                precision="bounded",
                tolerance=MirrorTolerance(relative=1e-12),
            ),
            body=(
                Input(
                    "expression",
                    TypeExpr.concrete(CORE_STRING),
                    default="a",
                    widget=StringWidget(
                        multiline=True,
                        completions=TextCompletions(
                            tuple(
                                TextCompletionItem(name, detail="Function")
                                for name in MATH_FUNCTIONS
                            )
                            + (TextCompletionItem("values", detail="Inputs in order"),)
                            + tuple(
                                TextCompletionItem(name, detail="Input")
                                for name in string.ascii_lowercase
                            )
                        ),
                    ),
                ),
                Group(
                    "values",
                    value=Input(
                        "value",
                        TypeExpr.union(CORE_FLOAT, CORE_INT, CORE_BOOLEAN),
                        pin_first=True,
                    ),
                    min_members=0,
                    optional_after_minimum=True,
                    keys=Named(tuple(string.ascii_lowercase)),
                ),
                Output("FLOAT", TypeExpr.concrete(CORE_FLOAT)),
                Output("INT", TypeExpr.concrete(CORE_INT)),
                Output("BOOL", TypeExpr.concrete(CORE_BOOLEAN)),
            ),
        )
        declared = with_identity_replacement(schema, "ComfyMathExpression")
        return replace(declared, replacements=(*declared.replacements, *schema.replacements))

    @classmethod
    def execute(cls, *, expression: str, values: Members[Item]) -> Mapping[str, object]:
        if not expression.strip():
            raise ValueError("Expression cannot be empty.")
        context = values.as_dict()
        context["values"] = [member.value for member in values]
        result = simple_eval(expression, names=context, functions=MATH_FUNCTIONS)
        if not isinstance(result, (int, float)):
            raise ValueError(
                f"Math Expression '{expression}' must evaluate to a numeric result, "
                f"got {type(result).__name__}: {result!r}"
            )
        try:
            float_result = float(result)
        except OverflowError:
            raise ValueError(
                f"Math Expression '{expression}' produced a result too large to "
                f"represent as a float: {result}"
            ) from None
        if not math.isfinite(float_result):
            raise ValueError(
                f"Math Expression '{expression}' produced a non-finite result: {result}"
            )
        return cls.outputs(FLOAT=float_result, INT=int(result), BOOL=bool(result))
