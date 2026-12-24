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


class _CpuIntermediates:
    """What model management answers about intermediates that stay on the CPU."""

    def __init__(self, torch: Any, args: Any) -> None:
        self._torch = torch
        self._args = args

    def intermediate_device(self) -> Any:
        return self._torch.device("cpu")

    def intermediate_dtype(self) -> Any:
        torch = self._torch
        return torch.float16 if self._args.fp16_intermediates else torch.float32


def latent_runtime() -> tuple[Any, Any]:
    """Torch, and where and in what element type a node creates an intermediate.

    Intermediates stay on the CPU unless the process keeps everything on the GPU, and
    the process's arguments say which without choosing a device. Only that case probes
    the devices and loads model management, so a node that makes an empty latent does
    not start the Python inference runtime for a graph that never runs it. A later node
    that needs the runtime starts it as if this one had not run.
    """
    torch = importlib.import_module("torch")
    args = importlib.import_module("dinkster_inference.cli_args").args
    if not args.gpu_only:
        return torch, _CpuIntermediates(torch, args)
    initialize_inference_process()
    return torch, importlib.import_module("dinkster_inference.model_management")
