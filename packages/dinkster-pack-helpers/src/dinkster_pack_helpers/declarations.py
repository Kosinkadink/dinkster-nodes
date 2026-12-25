"""Reusable node inputs and empty-latent declarations."""

from __future__ import annotations

import importlib
from typing import Any

from dinkster_api.v1 import Input, NodeSchema, NumberWidget, Output, initialize_inference_process

from .declaration_types import INT, LATENT


def integer_input(
    name: str, default: int, minimum: int, maximum: int, step: int | None = None
) -> Input:
    return Input(
        name,
        INT,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def image_latent_inputs() -> tuple[Input, ...]:
    return (
        integer_input("width", 1024, 16, 16384, 16),
        integer_input("height", 1024, 16, 16384, 16),
        integer_input("batch_size", 1, 1, 4096),
    )


def latent_schema(
    name: str,
    category: str,
    inputs: tuple[Input, ...],
    display: str | None = None,
    description: str = "",
) -> NodeSchema:
    return NodeSchema(
        node_type=name,
        display_name=display or "",
        category=category,
        description=description,
        body=(*inputs, Output("LATENT", LATENT)),
    )


def latent_runtime() -> tuple[Any, Any]:
    initialize_inference_process()
    return importlib.import_module("torch"), importlib.import_module(
        "dinkster_inference.model_management"
    )
