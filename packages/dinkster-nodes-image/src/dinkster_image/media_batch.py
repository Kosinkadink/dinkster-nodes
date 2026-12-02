"""Batch images or masks without changing their media kind."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    Choice,
    ComboOption,
    ComboWidget,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    StringWidget,
    TypeExpr,
    Use,
    materialize_image,
)

_MEDIA = TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))
_MASK = TypeExpr.concrete(MASK_TYPE)
_SEARCH = ("image", "mask", "video")


def _integer(name: str, default: int, minimum: int = 0, maximum: int = 16384) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_INT),
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=1),
    )


def _indexes() -> Input:
    return Input(
        "indexes",
        TypeExpr.concrete(CORE_STRING),
        default="0",
        widget=StringWidget(multiline=False),
        tooltip="Comma-separated indexes, starting at 0. Negative indexes count from the end.",
    )


def _parse_indexes(text: str) -> list[int]:
    try:
        return [int(value.strip()) for value in text.split(",") if value.strip()]
    except ValueError as exc:
        raise ValueError("indexes must be comma-separated whole numbers") from exc


class Batch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.image.batch"
        rules = [
            ReplacementRule(
                source,
                (
                    ReplacementCase.build(
                        target,
                        input_families={
                            "items": InputFamilyMapping.copy(
                                family,
                                source_template=(template,),
                                inputs={"item": MappingSource.copy(template)},
                                member_ids="targetPositions",
                            )
                        },
                        outputs={"batch": output},
                    ),
                ),
            )
            for source, family, template, output in (
                ("BatchImagesNode", "images", "image", "IMAGE"),
                ("BatchMasksNode", "masks", "mask", "MASK"),
            )
        ]
        rules.append(
            ReplacementRule(
                "ImageBatch",
                (
                    ReplacementCase.build(
                        target,
                        input_families={
                            "items": InputFamilyMapping.from_members(
                                InputFamilyMember.build(
                                    "item0", inputs={"item": MappingSource.copy("image1")}
                                ),
                                InputFamilyMember.build(
                                    "item1", inputs={"item": MappingSource.copy("image2")}
                                ),
                            )
                        },
                        outputs={"batch": "IMAGE"},
                    ),
                ),
            )
        )
        return NodeSchema(
            node_type=target,
            display_name="Batch",
            category="image/batch",
            body=(
                Group(
                    "items",
                    value=Input("item", _MEDIA),
                    min_members=1,
                    max_members=50,
                    optional_after_minimum=True,
                    keys=Numbered("item", start=0),
                ),
                Output("batch", _MEDIA),
            ),
            search_terms=(*_SEARCH, "Batch Images", "Batch Masks", "ImageBatch"),
            replacements=tuple(rules),
        )

    @classmethod
    def execute(cls, *, items: Members[Item]) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        arrays = [materialize_image(member.value) for member in items if member.value is not None]
        if not arrays:
            raise ValueError("connect at least one image or mask")
        first = arrays[0]
        if any(array.ndim != first.ndim for array in arrays):
            raise ValueError("a batch cannot mix images and masks")
        if first.ndim not in (3, 4):
            raise ValueError("a batch needs images or masks")
        channels = max(array.shape[-1] for array in arrays) if first.ndim == 4 else 0
        normalized: list[Any] = []
        for array in arrays:
            if channels and array.shape[-1] < channels:
                array = torch.nn.functional.pad(array, (0, channels - array.shape[-1]), value=1.0)
            if array.shape[1:3] != first.shape[1:3]:
                utils = importlib.import_module("dinkster_inference.utils")
                planes = array.movedim(-1, 1) if channels else array.unsqueeze(1)
                planes = utils.common_upscale(
                    planes, first.shape[2], first.shape[1], "bilinear", "center"
                )
                array = planes.movedim(1, -1) if channels else planes.squeeze(1)
            normalized.append(array)
        return cls.outputs(batch=torch.cat(normalized, dim=0))


class PickFromBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.image.pick_from_batch"
        return NodeSchema(
            node_type=target,
            display_name="Pick from Batch",
            category="image/batch",
            body=(
                Input("batch", _MEDIA),
                Choice(
                    "pick",
                    options=(
                        Option(
                            "range",
                            rows=(_integer("start", 0, -16384), Use("count")),
                        ),
                        Option("every nth", rows=(_integer("nth", 2, 1), _integer("offset", 0))),
                        Option("evenly spaced", rows=(Use("count"),)),
                        Option("indexes", rows=(_indexes(),)),
                    ),
                    shared=(_integer("count", 1, 1),),
                    default="range",
                ),
                Output("batch", _MEDIA),
            ),
            search_terms=(*_SEARCH, "Get Image from Batch", "ImageFromBatch", "select frames"),
            replacements=(
                ReplacementRule(
                    "ImageFromBatch",
                    (
                        ReplacementCase.build(
                            target,
                            slot_variants={"pick": "range"},
                            inputs={
                                "batch": MappingSource.copy("image"),
                                "pick.start": MappingSource.copy("batch_index"),
                                "pick.count": MappingSource.copy("length"),
                            },
                            outputs={"batch": "IMAGE"},
                        ),
                    ),
                    migration=ReplacementMigration(("batch_index", "length")),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, batch: Any, pick: Record) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        value = materialize_image(batch)
        size = len(value)
        if pick.key == "range":
            start, count = cast(int, pick["start"]), cast(int, pick["count"])
            if count < 1:
                raise ValueError("count must be positive")
            start = min(max(start + size if start < 0 else start, 0), max(0, size - 1))
            result = value[start : start + count]
        elif pick.key == "every nth":
            nth, offset = cast(int, pick["nth"]), cast(int, pick["offset"])
            if nth < 1 or offset < 0:
                raise ValueError("nth must be positive and offset must be non-negative")
            result = value[offset::nth]
        elif pick.key == "evenly spaced":
            count = cast(int, pick["count"])
            if count < 1:
                raise ValueError("count must be positive")
            indexes = torch.linspace(0, max(0, size - 1), count, device=value.device).round().long()
            result = value[indexes] if size else value[:0]
        elif pick.key == "indexes":
            indexes = _parse_indexes(str(pick["indexes"]))
            if any(index < -size or index >= size for index in indexes):
                raise ValueError("an index is outside the batch")
            result = value[indexes]
        else:
            raise ValueError(f"unknown pick: {pick.key}")
        return cls.outputs(batch=result.clone())


class EditBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.image.edit_batch",
            display_name="Edit Batch",
            category="image/batch",
            body=(
                Input("batch", _MEDIA),
                Choice(
                    "do",
                    options=(
                        Option("insert at indexes", rows=(Input("insert", _MEDIA), _indexes())),
                        Option("reverse"),
                        Option("shuffle", rows=(_integer("seed", 0, 0, (1 << 53) - 1),)),
                        Option(
                            "repeat",
                            rows=(
                                _integer("times", 2, 1, 4096),
                                Input(
                                    "order",
                                    TypeExpr.concrete(CORE_COMBO),
                                    default="each frame",
                                    widget=ComboWidget(
                                        (ComboOption("each frame"), ComboOption("whole batch"))
                                    ),
                                ),
                            ),
                        ),
                        Option("spread", rows=(_integer("gap", 1, 0, 4096),)),
                        Option("drop empty masks", rows=(Input("mask", _MASK),)),
                    ),
                    default="reverse",
                ),
                Output("batch", _MEDIA),
            ),
            search_terms=(*_SEARCH, "Repeat Image Batch", "RepeatImageBatch", "edit frames"),
            replacements=(
                ReplacementRule(
                    "RepeatImageBatch",
                    (
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            slot_variants={"do": "repeat"},
                            inputs={
                                "batch": MappingSource.copy("image"),
                                "do.times": MappingSource.copy("amount"),
                                "do.order": MappingSource.constant("whole batch"),
                            },
                            outputs={"batch": "IMAGE"},
                        ),
                    ),
                    migration=ReplacementMigration(("amount",)),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, batch: Any, do: Record) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        value = materialize_image(batch)
        size = len(value)
        if do.key == "insert at indexes":
            insert = materialize_image(do["insert"])
            if insert.shape[1:] != value.shape[1:]:
                raise ValueError("inserted frames must have the same kind and dimensions")
            indexes = _parse_indexes(str(do["indexes"]))
            count = size + len(indexes)
            indexes = [index + count if index < 0 else index for index in indexes]
            if indexes != sorted(set(indexes)) or any(
                index < 0 or index >= count for index in indexes
            ):
                raise ValueError("insertion indexes must be unique, increasing output positions")
            if indexes and not len(insert):
                raise ValueError("insert needs at least one frame")
            result = value.new_empty((count, *value.shape[1:]))
            keep = torch.ones(count, dtype=torch.bool, device=value.device)
            keep[indexes] = False
            result[keep] = value
            if indexes:
                result[indexes] = insert[
                    torch.arange(len(indexes), device=insert.device) % len(insert)
                ]
        elif do.key == "reverse":
            result = value.flip(0)
        elif do.key == "shuffle":
            seed = cast(int, do["seed"])
            generator = torch.Generator(device="cpu").manual_seed(seed)
            result = value[torch.randperm(size, generator=generator).to(value.device)]
        elif do.key == "repeat":
            times = cast(int, do["times"])
            if times < 1:
                raise ValueError("times must be positive")
            if do["order"] == "each frame":
                result = value.repeat_interleave(times, dim=0)
            elif do["order"] == "whole batch":
                result = value.repeat((times, *(1 for _ in value.shape[1:])))
            else:
                raise ValueError("unknown repeat order")
        elif do.key == "spread":
            gap = cast(int, do["gap"])
            if gap < 0:
                raise ValueError("gap must be non-negative")
            result = value.new_zeros((size + max(0, size - 1) * gap, *value.shape[1:]))
            result[:: gap + 1] = value
        elif do.key == "drop empty masks":
            mask = materialize_image(do["mask"])
            if mask.ndim != 3 or len(mask) != size:
                raise ValueError("mask must have one mask per batch frame")
            result = value[mask.flatten(1).ne(0).any(dim=1).to(value.device)]
        else:
            raise ValueError(f"unknown batch edit: {do.key}")
        return cls.outputs(batch=result)
