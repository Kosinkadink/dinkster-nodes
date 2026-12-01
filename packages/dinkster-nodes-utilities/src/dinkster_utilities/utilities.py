"""Numeric conversion, seed, and value inspection nodes."""

from __future__ import annotations

import importlib
import json
import math
import sys
from collections.abc import Mapping

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    Formula,
    Input,
    MirrorBinding,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    Value,
    report_progress,
    with_identity_replacement,
)


class ComfyNumberConvert(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.utilities.comfy_number_convert",
            display_name="Convert Number",
            category="utilities",
            mirror_bindings={"held": MirrorBinding("value")},
            derived={
                "numeric_value": Formula("float(held)"),
                "text_value": Formula("number(strip(held))"),
            },
            body=(
                Input(
                    "value",
                    TypeExpr.union(CORE_INT, CORE_FLOAT, CORE_STRING, CORE_BOOLEAN),
                    label="value",
                    pin_first=True,
                ),
                Output(
                    "FLOAT",
                    TypeExpr.concrete(CORE_FLOAT),
                    mirror=Formula("numeric_value if known(numeric_value) else float(text_value)"),
                ),
                Output(
                    "INT",
                    TypeExpr.concrete(CORE_INT),
                    mirror=Formula("int(held) if known(numeric_value) else int(text_value)"),
                ),
            ),
        )
        return with_identity_replacement(schema, "ComfyNumberConvert")

    @classmethod
    def execute(cls, *, value: object) -> Mapping[str, object]:
        if isinstance(value, bool):
            float_val = 1.0 if value else 0.0
            int_val = 1 if value else 0
        elif isinstance(value, int):
            float_val = float(value)
            int_val = value
        elif isinstance(value, float):
            float_val = value
            int_val = int(value)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                raise ValueError("Cannot convert empty string to number.")
            try:
                float_val = float(text)
            except ValueError:
                raise ValueError(f"Cannot convert string to number: {value!r}") from None
            if not math.isfinite(float_val):
                raise ValueError(f"Cannot convert non-finite value to number: {float_val}")
            try:
                int_val = int(text)
            except ValueError:
                int_val = int(float_val)
        else:
            raise TypeError(f"Unsupported input type: {type(value).__name__}")

        if not math.isfinite(float_val):
            raise ValueError(f"Cannot convert non-finite value to number: {float_val}")
        return cls.outputs(FLOAT=float_val, INT=int_val)


class SeedNode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.utilities.seed_node",
            display_name="Seed",
            category="utilities",
            preview_section=False,
            mirror_bindings={"held": MirrorBinding("seed")},
            body=(
                Input(
                    "seed",
                    TypeExpr.concrete(CORE_INT),
                    widget=NumberWidget(min=0, max=sys.maxsize),
                    after_run="fixed",
                    seed=True,
                ),
                Output("seed", TypeExpr.concrete(CORE_INT), mirror=Formula("held")),
            ),
        )
        return with_identity_replacement(schema, "SeedNode")

    @classmethod
    def execute(cls, *, seed: int) -> Mapping[str, object]:
        return cls.outputs(seed=seed)


class PreviewAny(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        source_type = TypeExpr.variable("source_type")
        schema = NodeSchema(
            node_type="dinkster.utilities.preview_any",
            display_name="Preview as Text",
            category="utilities",
            description="Preview any input value as text.",
            mirror_bindings={
                "held": MirrorBinding("source"),
                "held_list": MirrorBinding("source", shape="list"),
            },
            body=(
                Output(
                    "STRING",
                    TypeExpr.concrete(CORE_STRING),
                    preview=True,
                    mirror=Formula("'None' if held == None else str(held)"),
                ),
                Input("source", source_type),
                Output(
                    "source",
                    source_type,
                    mirror=Formula("held if known(held) else held_list"),
                ),
            ),
            output_node=True,
            input_values=True,
            search_terms=(
                "preview",
                "preview text",
                "show output",
                "inspect",
                "debug",
                "print value",
                "show text",
            ),
        )
        return with_identity_replacement(schema, "PreviewAny")

    @classmethod
    def execute(cls, *, input_values: Mapping[str, Value]) -> Mapping[str, object]:
        envelope = input_values["source"]
        try:
            source = envelope.resolve()
        except Exception:
            value = f"This input cannot be displayed as text ({envelope.type_id})."
            report_progress(1, 1, text=value)
            return cls.outputs(STRING=value, source=envelope)
        torch = importlib.import_module("torch")
        torch.set_printoptions(edgeitems=6)
        value = "None"
        if isinstance(source, str):
            value = source
        elif isinstance(source, (int, float, bool)):
            value = str(source)
        elif source is not None:
            try:
                value = json.dumps(source, indent=4, ensure_ascii=False)
            except Exception:
                try:
                    value = str(source)
                except Exception:
                    value = "source exists, but could not be serialized."
        torch.set_printoptions()
        report_progress(1, 1, text=value)
        return cls.outputs(STRING=value, source=envelope)
