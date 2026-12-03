"""Draft image-list conversions and rebatching."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import numpy as np
from dinkster_api.v1 import Choice, Input, Node, NodeSchema, Option, Output, TypeExpr

from .geometry import IMAGE, INT
from .migration import with_v1_migration
from .support import (
    INTERPOLATION_OPTIONS,
    Interpolation,
    check_output_size,
    combo_input,
    image_array,
    materialized_inputs,
    number_input,
    resize_to_fill,
)

IMAGE_LIST = TypeExpr.list_of(IMAGE)


def _as_image_list(value: object) -> list[np.ndarray]:
    if not isinstance(value, (list, tuple)):
        raise TypeError("images must be a typed list")
    values = cast("list[object] | tuple[object, ...]", value)
    if not values:
        raise ValueError("images must not be empty")
    return [image_array(item, subject=f"image {index}") for index, item in enumerate(values)]


def _batch_from_list(values: object, *, shape_policy: str, interpolation: str) -> np.ndarray:
    if shape_policy not in ("strict", "resize_to_first"):
        raise ValueError(f"unknown shape policy: {shape_policy}")
    arrays = _as_image_list(values)
    first = arrays[0]
    normalized: list[np.ndarray] = []
    for index, array in enumerate(arrays):
        if array.shape[3] != first.shape[3]:
            raise ValueError(
                f"image {index} channels must match the first image, got "
                f"{array.shape[3]} and {first.shape[3]}"
            )
        if array.shape[1:3] != first.shape[1:3]:
            if shape_policy == "strict":
                raise ValueError(
                    f"image {index} dimensions must match the first image, got "
                    f"{array.shape[1:3]} and {first.shape[1:3]}"
                )
            array = resize_to_fill(
                array,
                int(first.shape[2]),
                int(first.shape[1]),
                cast("Interpolation", interpolation),
            )
        normalized.append(array)
    check_output_size((sum(len(array) for array in normalized), *first.shape[1:]))
    return np.ascontiguousarray(np.concatenate(normalized, axis=0))


class ImageBatchToList(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.batch.to_list",
            display_name="Image Batch to List",
            category="image/batch",
            body=(Input("image", IMAGE), Output("images", IMAGE_LIST)),
            search_terms=("ImageBatchToList", "split image batch"),
        )

    @classmethod
    def execute(cls, *, image: object) -> Mapping[str, object]:
        array = image_array(image)
        return cls.outputs(
            images=[np.ascontiguousarray(array[index : index + 1]) for index in range(len(array))]
        )


class ImageListToBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_v1_migration(
            NodeSchema(
                version=2,
                node_type="dinkster.image.list.to_batch",
                display_name="Image List to Batch",
                category="image/batch",
                body=(
                    Input("images", IMAGE_LIST),
                    Choice(
                        "shape_policy",
                        options=(
                            Option("strict"),
                            Option(
                                "resize_to_first",
                                rows=(
                                    combo_input("interpolation", INTERPOLATION_OPTIONS, "bicubic"),
                                ),
                            ),
                        ),
                        default="strict",
                    ),
                    Output("image", IMAGE, preview=True),
                ),
                search_terms=("ImageListToBatch", "combine image list"),
            )
        )

    @classmethod
    @materialized_inputs
    def execute(
        cls, *, images: object, shape_policy: str = "strict", interpolation: str = "bicubic"
    ) -> Mapping[str, object]:
        return cls.outputs(
            image=_batch_from_list(images, shape_policy=shape_policy, interpolation=interpolation)
        )


class ImageRebatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.rebatch",
            display_name="Rebatch Images",
            category="image/batch",
            body=(
                Input("images", IMAGE_LIST),
                number_input("batch_size", INT, 1, minimum=1, maximum=4096, step=1),
                Output("images", IMAGE_LIST),
            ),
            search_terms=("RebatchImages", "change image batch size"),
        )

    @classmethod
    def execute(cls, *, images: object, batch_size: int = 1) -> Mapping[str, object]:
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        arrays = _as_image_list(images)
        frames = [array[index : index + 1] for array in arrays for index in range(len(array))]
        return cls.outputs(
            images=[
                np.ascontiguousarray(np.concatenate(frames[index : index + batch_size], axis=0))
                for index in range(0, len(frames), batch_size)
            ]
        )


BATCH_NODES: tuple[type[Node], ...] = (ImageBatchToList, ImageListToBatch, ImageRebatch)

__all__ = ["BATCH_NODES", "IMAGE_LIST", "ImageBatchToList", "ImageListToBatch", "ImageRebatch"]
