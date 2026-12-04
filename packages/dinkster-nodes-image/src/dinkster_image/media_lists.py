"""Convert homogeneous lists of pictures or masks to and from batches."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    IMAGE_TYPE,
    MASK_TYPE,
    Choice,
    Formula,
    Input,
    Node,
    NodeSchema,
    Option,
    Output,
    Record,
    Rule,
    Section,
    TypeExpr,
)

from .size import combo, tensor
from .support import INTERPOLATION_OPTIONS

_MEDIA = TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))
_LIST = TypeExpr.list_of(_MEDIA)
_SEARCH = ("image", "mask", "list", "batch", "split", "combine", "join")


class ListToBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.list_to_batch",
            display_name="List to Batch",
            category="image/batch",
            body=(
                Input("list", _LIST),
                Choice(
                    "if_sizes_differ",
                    label="if sizes differ",
                    default="stop",
                    options=(
                        Option("stop"),
                        Option(
                            "resize to the first",
                            rows=(
                                Section(
                                    "advanced",
                                    label="Advanced",
                                    collapsed=True,
                                    rows=(
                                        combo("interpolation", INTERPOLATION_OPTIONS, "bicubic"),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
                Output("batch", _MEDIA),
            ),
            validate=(
                Rule(Formula("list_count(list) > 0"), "The list is empty."),
                Rule(
                    Formula(
                        "if_sizes_differ != 'stop' or len(sizes(list)) < 2 or "
                        "all([size == sizes(list)[0] for size in sizes(list)])"
                    ),
                    Formula(
                        "'The ' + ('masks' if kind(list) == 'mask' else 'pictures') + "
                        "' differ in size: ' + sizes(list)[0] + ' and ' + "
                        "[size for size in sizes(list) if size != sizes(list)[0]][0] + '.'",
                        fallback="The items differ in size.",
                    ),
                ),
            ),
            search_terms=(*_SEARCH, "Image List to Batch", "ImageListToBatch"),
        )

    @classmethod
    def execute(cls, *, list: Sequence[Any], if_sizes_differ: Record) -> Mapping[str, object]:
        if not list:
            raise ValueError("The list is empty.")
        if if_sizes_differ.key not in ("stop", "resize to the first"):
            raise ValueError("Unknown size policy.")
        arrays = [tensor(item) for item in list]
        first, mask = arrays[0]
        if any(is_mask != mask for _, is_mask in arrays):
            raise ValueError("A list cannot mix pictures and masks.")
        if any(array.ndim != 4 for array, _ in arrays):
            raise ValueError("The list needs pictures or masks.")
        if any(array.shape[-1] != first.shape[-1] for array, _ in arrays):
            raise ValueError("The pictures have different numbers of channels.")
        normalized: list[Any] = []
        for array, _ in arrays:
            if array.shape[1:3] != first.shape[1:3]:
                if if_sizes_differ.key == "stop":
                    subject = "masks" if mask else "pictures"
                    raise ValueError(
                        f"The {subject} differ in size: {first.shape[2]} x {first.shape[1]} "
                        f"and {array.shape[2]} x {array.shape[1]}."
                    )
                utils = importlib.import_module("dinkster_inference.utils")
                array = utils.common_upscale(
                    array.movedim(-1, 1),
                    first.shape[2],
                    first.shape[1],
                    str(if_sizes_differ["interpolation"]),
                    "center",
                ).movedim(1, -1)
            normalized.append(array)
        torch = importlib.import_module("torch")
        batch = torch.cat(normalized)
        return cls.outputs(batch=batch.squeeze(-1) if mask else batch)


class BatchToList(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.batch_to_list",
            display_name="Batch to List",
            category="image/batch",
            body=(
                Input("batch", _MEDIA),
                Output("list", _LIST, list_count=Formula("frames(batch)")),
            ),
            search_terms=(*_SEARCH, "Image Batch to List", "ImageBatchToList"),
        )

    @classmethod
    def execute(cls, *, batch: Any) -> Mapping[str, object]:
        value, mask = tensor(batch)
        if value.ndim != 4:
            raise ValueError("The batch needs pictures or masks.")
        if mask:
            value = value.squeeze(-1)
        return cls.outputs(list=[value[index : index + 1] for index in range(len(value))])
