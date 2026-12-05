"""Math expressions evaluated with the core node's bounded function table."""

from __future__ import annotations

import importlib
import math
import string
import sys
from collections.abc import Callable, Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    Group,
    Input,
    Item,
    Members,
    MirrorSpec,
    MirrorTolerance,
    Named,
    Node,
    NodeSchema,
    Output,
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
                    min_members=1,
                    optional_after_minimum=True,
                    keys=Named(tuple(string.ascii_lowercase)),
                ),
                Output("FLOAT", TypeExpr.concrete(CORE_FLOAT)),
                Output("INT", TypeExpr.concrete(CORE_INT)),
                Output("BOOL", TypeExpr.concrete(CORE_BOOLEAN)),
            ),
        )
        return with_identity_replacement(schema, "ComfyMathExpression")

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
