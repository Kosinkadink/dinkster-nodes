"""Convert homogeneous lists of pictures or masks to and from batches."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    IMAGE_TYPE,
    MASK_TYPE,
    Formula,
    Input,
    Node,
    NodeSchema,
    Output,
    Record,
    Rule,
    TypeExpr,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    batch_size_rule,
    match_image_transparency,
    match_media_sizes,
)

from .size import tensor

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
                batch_resize_section(),
                Output("batch", _MEDIA),
            ),
            validate=(
                Rule(Formula("list_count(list) > 0"), "The list is empty."),
                batch_size_rule("list"),
            ),
            search_terms=(*_SEARCH, "Image List to Batch", "ImageListToBatch"),
        )

    @classmethod
    def execute(
        cls, *, list: Sequence[Any], if_sizes_differ: Record | None = None
    ) -> Mapping[str, object]:
        if not list:
            raise ValueError("The list is empty.")
        arrays = [tensor(item) for item in list]
        first, mask = arrays[0]
        if any(is_mask != mask for _, is_mask in arrays):
            raise ValueError("A list cannot mix pictures and masks.")
        if any(array.ndim != 4 for array, _ in arrays):
            raise ValueError("The list needs pictures or masks.")
        values = [array.squeeze(-1) if mask else array for array, _ in arrays]
        if not mask:
            values = match_image_transparency(values)
        if not mask and any(array.shape[-1] != values[0].shape[-1] for array in values):
            raise ValueError("The pictures have different numbers of channels.")
        normalized = match_media_sizes(values, if_sizes_differ)
        torch = importlib.import_module("torch")
        return cls.outputs(batch=torch.cat(normalized))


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
