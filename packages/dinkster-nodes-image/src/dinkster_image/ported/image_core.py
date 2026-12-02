"""Core image creation, batching and color nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_INT,
    IMAGE_TYPE,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)


def _integer(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
    step: int | None = None,
) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_INT),
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def _schema(
    node_type: str, display_name: str, category: str, inputs: tuple[Input, ...]
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        body=(
            *inputs,
            Output("IMAGE", _IMAGE),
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
                (Input("image", _IMAGE),),
            ),
            "ImageInvert",
        )

    @classmethod
    def execute(cls, *, image: Any) -> Mapping[str, object]:
        output = 1.0 - image
        if image.shape[-1] == 4:
            output[..., 3] = image[..., 3]
        return cls.outputs(IMAGE=output)


class ImageBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.image.image_batch",
                "Batch Images (DEPRECATED)",
                "image/batch",
                (Input("image1", _IMAGE), Input("image2", _IMAGE)),
            ),
            "ImageBatch",
        )

    @classmethod
    def execute(cls, *, image1: Any, image2: Any) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        utils = importlib.import_module("dinkster_inference.utils")
        image1, image2 = materialize_image(image1), materialize_image(image2)
        if image1.shape[-1] != image2.shape[-1]:
            if image1.shape[-1] > image2.shape[-1]:
                image2 = torch.nn.functional.pad(image2, (0, 1), mode="constant", value=1.0)
            else:
                image1 = torch.nn.functional.pad(image1, (0, 1), mode="constant", value=1.0)
        if image1.shape[1:] != image2.shape[1:]:
            image2 = utils.common_upscale(
                image2.movedim(-1, 1), image1.shape[2], image1.shape[1], "bilinear", "center"
            ).movedim(1, -1)
        return cls.outputs(IMAGE=torch.cat((image1, image2), dim=0))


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
