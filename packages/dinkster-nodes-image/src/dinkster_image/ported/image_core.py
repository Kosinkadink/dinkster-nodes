"""Core image creation, batching and color nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_INT,
    Formula,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declarations import integer_input as _integer


def _schema(
    node_type: str,
    display_name: str,
    category: str,
    inputs: tuple[Input, ...],
    output_bytes: str,
    output: Output | None = None,
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        tables={"shared_compute_v1": {"scratch": output_bytes, "outputs": {"IMAGE": output_bytes}}},
        body=(
            *inputs,
            output if output is not None else Output("IMAGE", _IMAGE, preserve_precision=False),
        ),
    )


class ImageInvert(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.image.image_invert",
                "Invert Image Colors",
                "image/color",
                (Input("image", _IMAGE, preserve_precision=False),),
                "image.pixels * image.channels * 4",
            ),
            "ImageInvert",
        )

    @classmethod
    def execute(cls, *, image: Any) -> Mapping[str, object]:
        output = 1.0 - image
        if image.shape[-1] == 4:
            output[..., 3] = image[..., 3]
        return cls.outputs(IMAGE=output)


class EmptyImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.image.empty_image",
                "Empty Image",
                "image",
                (
                    _integer("width", 512, 1, 16384, 1),
                    _integer("height", 512, 1, 16384, 1),
                    _integer("batch_size", 1, 1, 4096),
                    Input(
                        "color",
                        TypeExpr.concrete(CORE_INT),
                        default=0,
                        widget=NumberWidget(min=0, max=0xFFFFFF, step=1, display="color"),
                    ),
                ),
                "width * height * batch_size * 12",
                Output(
                    "IMAGE",
                    _IMAGE,
                    media_facts={
                        "width": Formula("width"),
                        "height": Formula("height"),
                        "frames": Formula("batch_size"),
                    },
                ),
            ),
            "EmptyImage",
        )

    @classmethod
    def execute(
        cls, *, width: int, height: int, batch_size: int = 1, color: int = 0
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        dtype, device = management.intermediate_dtype(), management.intermediate_device()
        channels = [
            torch.full(
                [batch_size, height, width, 1],
                ((color >> shift) & 0xFF) / 0xFF,
                device=device,
                dtype=dtype,
            )
            for shift in (16, 8, 0)
        ]
        return cls.outputs(IMAGE=torch.cat(channels, dim=-1))
