"""Batch images or masks without changing their media kind."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    BooleanWidget,
    Choice,
    ComboOption,
    ComboWidget,
    Formula,
    Group,
    IndexedInputChain,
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
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    StringWidget,
    TypeExpr,
    Use,
    ValueTransform,
    materialize_image,
    repeat_edit,
    reverse_edit,
    select_range_edit,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    batch_size_rule,
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
)

from .support import is_non_cpu_tensor, media_dimensions, record_media_edits

_MEDIA = TypeExpr.variable("media", (IMAGE_TYPE, MASK_TYPE))
_MASK = TypeExpr.concrete(MASK_TYPE)
_SEARCH = ("image", "mask", "video")


def _unwired_image_batch_input(first: int, last: int) -> ReplacementPredicate:
    if first == last:
        return ReplacementPredicate.all_of(
            ReplacementPredicate.value_equals("inputcount", first),
            ReplacementPredicate.not_(ReplacementPredicate.input_connected(f"image_{first}")),
        )
    middle = (first + last) // 2
    # Share prefix checks across count ranges instead of listing every prefix for every count.
    return ReplacementPredicate.any_of(
        _unwired_image_batch_input(first, middle),
        ReplacementPredicate.all_of(
            ReplacementPredicate.any_of(
                *(
                    ReplacementPredicate.value_equals("inputcount", count)
                    for count in range(middle + 1, last + 1)
                )
            ),
            ReplacementPredicate.any_of(
                *(
                    ReplacementPredicate.not_(
                        ReplacementPredicate.input_connected(f"image_{index}")
                    )
                    for index in range(first, middle + 1)
                ),
                _unwired_image_batch_input(middle + 1, last),
            ),
        ),
    )


def _integer(name: str, default: int, minimum: int = 0, maximum: int = 16384) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_INT),
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=1),
    )


def _indexes(*, ranges: bool = False) -> Input:
    return Input(
        "indexes",
        TypeExpr.concrete(CORE_STRING),
        default="0",
        widget=StringWidget(multiline=False),
        accepts_list=CORE_INT,
        tooltip=(
            "Positions start at 0; negative positions count from the end. "
            "Ranges use start:end:step, excluding end; open bounds mean start/end of batch. "
            "For example: 0, 2, 5:10:2."
            if ranges
            else "Comma-separated indexes, starting at 0. Negative indexes count from the end."
        ),
    )


def _parse_indexes(
    value: str | list[int], *, size: int | None = None, skip_missing: bool = False
) -> list[int]:
    indexes: list[int] = []
    try:
        for token in value.split(",") if isinstance(value, str) else map(str, value):
            token = token.strip()
            if not token:
                continue
            if size is None or ":" not in token:
                index = int(token)
                if size is not None:
                    index = index + size if index < 0 else index
                    if not 0 <= index < size:
                        if skip_missing:
                            continue
                        raise IndexError("an index is outside the batch")
                indexes.append(index)
                continue
            parts = token.split(":")
            if len(parts) not in (2, 3):
                raise ValueError("a range needs start:end:step")
            bounds = [int(part) if part.strip() else None for part in parts]
            start, end = bounds[:2]
            step = bounds[2] if len(bounds) == 3 and bounds[2] is not None else 1
            if step == 0:
                raise ValueError("a range step cannot be zero")
            if start is None or end is None:
                indexes.extend(range(*slice(start, end, step).indices(size)))
                continue
            start = start + size if start < 0 else start
            end = end + size if end < 0 else end
            positions = range(start, end, step)
            if not positions:
                continue
            if not skip_missing and not (0 <= positions[0] < size and 0 <= positions[-1] < size):
                raise IndexError("an index is outside the batch")
            # Intersect with the valid positions without changing the range's phase.
            if step > 0:
                start += max(0, (-start + step - 1) // step) * step
                end = min(end, size)
            else:
                start -= max(0, (start - size - step) // -step) * -step
                end = max(end, -1)
            indexes.extend(range(start, end, step))
    except ValueError as exc:
        raise ValueError(
            "indexes must be whole numbers or start:end:step ranges with a nonzero step"
        ) from exc
    return indexes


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
                        slot_variants={"if_sizes_differ": "resize to the first"},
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
                        slot_variants={"if_sizes_differ": "resize to the first"},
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
        rules.extend(
            ReplacementRule(
                source,
                tuple(
                    ReplacementCase.build(
                        target,
                        when=ReplacementPredicate.value_equals("merge_strategy", "match larger")
                        if largest
                        else None,
                        slot_variants={
                            "if_sizes_differ": "resize to the largest"
                            if largest
                            else "resize to the first"
                        },
                        inputs={
                            "if_sizes_differ.method": MappingSource.from_value(
                                "scale_method",
                                ValueTransform.enum_rename(
                                    {
                                        "nearest-exact": "nearest-exact",
                                        "bilinear": "bilinear",
                                        "area": "area",
                                        "bicubic": "bicubic",
                                        "bislerp": "bilinear",
                                    }
                                ),
                            ),
                            "if_sizes_differ.fit": MappingSource.from_value(
                                "crop",
                                ValueTransform.enum_rename(
                                    {"center": "fill and crop", "disabled": "stretch"}
                                ),
                            ),
                        },
                        input_families={
                            "items": InputFamilyMapping.from_members(
                                *(
                                    InputFamilyMember.build(
                                        f"item{index}", inputs={"item": MappingSource.copy(name)}
                                    )
                                    for index, name in enumerate(names)
                                )
                            )
                        },
                        nodes={"info": ReplacementNode.build("dinkster.image.info")},
                        links=(ReplacementLink("batch", "info:image"),),
                        outputs={"batch": output, "info:count": "count"},
                        discard_inputs=("merge_strategy", "scale_method", "crop"),
                        warning='With VHS merge strategy "match B", Dinkster fits to the first '
                        "input instead, and bislerp scaling becomes bilinear.",
                    )
                    for largest in (True, False)
                ),
                migration=ReplacementMigration((*names, "merge_strategy", "scale_method", "crop")),
                source_body=(
                    *(Input(name, TypeExpr.concrete(output)) for name in names),
                    *(
                        Input(
                            name,
                            TypeExpr.concrete(CORE_STRING),
                            default=default,
                            widget=StringWidget(),
                        )
                        for name, default in (
                            ("merge_strategy", "match A"),
                            ("scale_method", "nearest-exact"),
                            ("crop", "disabled"),
                        )
                    ),
                    Output(output, TypeExpr.concrete(output)),
                    Output("count", TypeExpr.concrete(CORE_INT)),
                ),
            )
            for source, names, output in (
                ("VHS_MergeImages", ("images_A", "images_B"), "IMAGE"),
                ("VHS_MergeMasks", ("mask_A", "mask_B"), "MASK"),
            )
        )
        for source, name, output, method, fit in (
            ("MaskBatchMulti", "mask", "masks", "bicubic", "stretch"),
            ("ImageBatchMulti", "image", "images", "bilinear", "fill and crop"),
        ):
            media = TypeExpr.concrete(MASK_TYPE if name == "mask" else IMAGE_TYPE)
            rules.append(
                ReplacementRule(
                    source,
                    cases=tuple(
                        ReplacementCase.build(
                            target,
                            when=when,
                            indexed_inputs=IndexedInputChain(
                                count_input="inputcount",
                                min_count=2,
                                max_count=1000,
                                source_prefix=name,
                                target_family="items",
                                target_member="item",
                                member_prefix="item",
                                capacity=50,
                            ),
                            slot_variants={"if_sizes_differ": "resize to the first"},
                            inputs={
                                "if_sizes_differ.method": MappingSource.constant(method),
                                "if_sizes_differ.fit": MappingSource.constant(fit),
                            },
                            outputs={"batch": output},
                            warning=warning,
                        )
                        for when, warning in (
                            (
                                (
                                    _unwired_image_batch_input(2, 1000),
                                    "Unwired inputs add no black frames, "
                                    "so the batch may be shorter.",
                                ),
                                (None, ""),
                            )
                            if name == "image"
                            else ((None, ""),)
                        )
                    ),
                    migration=ReplacementMigration(
                        ("inputcount", *(f"{name}_{index}" for index in range(1, 1001)))
                    ),
                    source_body=(
                        _integer("inputcount", 2, 2, 1000),
                        *(
                            Input(f"{name}_{index}", media, required=name == "mask" or index == 1)
                            for index in range(1, 1001)
                        ),
                        Output(output, media),
                    ),
                )
            )
        return NodeSchema(
            node_type=target,
            display_name="Batch",
            category="image/batch",
            body=(
                Output("batch", _MEDIA, own_row=True),
                Group(
                    "items",
                    value=Input("item", _MEDIA),
                    min_members=1,
                    max_members=50,
                    optional_after_minimum=True,
                    keys=Numbered("item", start=0),
                ),
                batch_resize_section(),
            ),
            search_terms=(*_SEARCH, "Batch Images", "Batch Masks", "ImageBatch"),
            validate=(batch_size_rule("items"),),
            replacements=tuple(rules),
        )

    @classmethod
    def execute(
        cls, *, items: Members[Item], if_sizes_differ: Record | None = None
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        arrays = [materialize_image(member.value) for member in items if member.value is not None]
        if not arrays:
            raise ValueError("connect at least one image or mask")
        first = arrays[0]
        if any(array.ndim != first.ndim for array in arrays):
            raise ValueError("a batch cannot mix images and masks")
        if first.ndim not in (3, 4):
            raise ValueError("a batch needs images or masks")
        if first.ndim == 4:
            arrays = match_image_channels(arrays, kind="join", node="Batch")
        return cls.outputs(batch=torch.cat(match_media_sizes(arrays, if_sizes_differ), dim=0))


class PickFromBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.image.pick_from_batch"
        return NodeSchema(
            node_type=target,
            display_name="Pick from Batch",
            category="image/batch",
            body=(
                Input("batch", _MEDIA, accepts_edits=True),
                Choice(
                    "pick",
                    options=(
                        Option(
                            "range",
                            rows=(_integer("start", 0, -16384), Use("count")),
                        ),
                        Option("every nth", rows=(_integer("nth", 2, 1), _integer("offset", 0))),
                        Option("evenly spaced", rows=(Use("count"),)),
                        Option("indexes", rows=(_indexes(ranges=True),)),
                        Option(
                            "random", rows=(Use("count"), _integer("seed", 0, 0, (1 << 53) - 1))
                        ),
                    ),
                    shared=(_integer("count", 1),),
                    default="range",
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "stop_if_missing",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=True,
                            label="stop if missing",
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Input(
                            "stop_if_empty",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=True,
                            label="stop if empty",
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Output("batch", _MEDIA),
            ),
            search_terms=(*_SEARCH, "Get Image from Batch", "ImageFromBatch", "select frames"),
            replacements=(
                ReplacementRule(
                    "_BatchOps",
                    migration=ReplacementMigration(("batch", "operation", "amount", "batch_b")),
                    source_body=(
                        Input("batch", _MEDIA),
                        Input(
                            "operation",
                            TypeExpr.concrete(CORE_COMBO),
                            default="max_count",
                            widget=ComboWidget(
                                options=(
                                    "max_count",
                                    "trim_start",
                                    "trim_end",
                                    "keep_end",
                                    "concat",
                                )
                            ),
                        ),
                        _integer("amount", 0),
                        Input("batch_b", _MEDIA, required=False),
                        Output("output", _MEDIA),
                    ),
                    cases=(
                        *(
                            ReplacementCase.build(
                                "dinkster.image.batch",
                                slot_variants={"if_sizes_differ": "stop"},
                                when=ReplacementPredicate.all_of(
                                    ReplacementPredicate.value_equals("operation", "concat"),
                                    *(
                                        (ReplacementPredicate.input_connected("batch_b"),)
                                        if second
                                        else ()
                                    ),
                                ),
                                input_families={
                                    "items": InputFamilyMapping.from_members(
                                        *(
                                            InputFamilyMember.build(
                                                f"item{index}",
                                                inputs={"item": MappingSource.copy(name)},
                                            )
                                            for index, name in enumerate(
                                                ("batch", "batch_b") if second else ("batch",)
                                            )
                                        )
                                    ),
                                },
                                outputs={"batch": "output"},
                            )
                            for second in (True, False)
                        ),
                        *(
                            ReplacementCase.build(
                                target,
                                when=ReplacementPredicate.value_equals("operation", operation)
                                if operation != "max_count"
                                else None,
                                nodes={
                                    "amount": ReplacementNode("dinkster.utilities.primitive_int"),
                                    "math": ReplacementNode("dinkster.utilities.math_expression"),
                                    **(
                                        {"info": ReplacementNode("dinkster.image.info")}
                                        if operation != "keep_end"
                                        else {}
                                    ),
                                }
                                if operation != "trim_start"
                                else {},
                                slot_variants={"pick": "range"},
                                inputs={
                                    "stop_if_empty": MappingSource.constant(False),
                                    "stop_if_missing": MappingSource.constant(False),
                                    **(
                                        {"batch": MappingSource.copy("batch")}
                                        if operation in ("trim_start", "keep_end")
                                        else {}
                                    ),
                                    **(
                                        {"amount:value": MappingSource.copy("amount")}
                                        if operation != "trim_start"
                                        else {}
                                    ),
                                    **(
                                        {
                                            "info:image": MappingSource.copy("batch"),
                                            "math:expression": MappingSource.constant(
                                                "b if a <= 0 else min(a, b)"
                                                if operation == "max_count"
                                                else "b if a <= 0 or a >= b else b - a"
                                            ),
                                        }
                                        if operation in ("max_count", "trim_end")
                                        else {
                                            **(
                                                {"pick.start": MappingSource.copy("amount")}
                                                if operation == "trim_start"
                                                else {
                                                    "math:expression": MappingSource.constant("-a")
                                                }
                                            ),
                                            "pick.count": MappingSource.constant(16384),
                                        }
                                    ),
                                },
                                input_families={
                                    "math:values": InputFamilyMapping.from_members(
                                        InputFamilyMember.build("a", inputs={}),
                                        *(
                                            (InputFamilyMember.build("b", inputs={}),)
                                            if operation != "keep_end"
                                            else ()
                                        ),
                                    )
                                }
                                if operation != "trim_start"
                                else {},
                                links=(
                                    ReplacementLink("amount:INT", "math:values.a"),
                                    *(
                                        (
                                            ReplacementLink("info:count", "math:values.b"),
                                            ReplacementLink("info:image", "batch"),
                                        )
                                        if operation != "keep_end"
                                        else ()
                                    ),
                                    ReplacementLink(
                                        "math:INT",
                                        "pick.start" if operation == "keep_end" else "pick.count",
                                    ),
                                )
                                if operation != "trim_start"
                                else (),
                                outputs={"batch": "output"},
                                warning="Trimming every frame from the start leaves the last frame."
                                if operation == "trim_start"
                                else "",
                            )
                            for operation in ("trim_start", "keep_end", "trim_end", "max_count")
                        ),
                    ),
                ),
                ReplacementRule(
                    "RandomImageFromBatch",
                    migration=ReplacementMigration(
                        (
                            "input",
                            "start_index",
                            "end_index",
                            "num_frames",
                            "randomness",
                            "min_distance",
                            "max_distance",
                            "seed",
                        )
                    ),
                    source_body=(
                        Input("input", _MEDIA),
                        _integer("start_index", 0, -4096, 4096),
                        _integer("end_index", -1, -4096, 4096),
                        _integer("num_frames", 1, 1, 4096),
                        Input(
                            "randomness",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=1.0,
                            widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                        ),
                        _integer("min_distance", 0, 0, 4096),
                        _integer("max_distance", 0, 0, 4096),
                        _integer("seed", 0, 0, (1 << 64) - 1),
                        Output("output", _MEDIA),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            target,
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("num_frames")
                                ),
                                ReplacementPredicate.value_equals("num_frames", 1),
                            )
                            if single_frame
                            else None,
                            slot_variants={"pick": "random"},
                            inputs={
                                "batch": MappingSource.copy("input"),
                                "pick.count": MappingSource.copy("num_frames"),
                                "pick.seed": MappingSource.copy("seed"),
                                "stop_if_empty": MappingSource.constant(False),
                            },
                            outputs={"batch": "output"},
                            discard_inputs=(
                                "start_index",
                                "end_index",
                                "randomness",
                                "min_distance",
                                "max_distance",
                            ),
                            warning=(
                                "The pick may differ. The sampling window, randomness and spacing "
                                "rules are not kept."
                                + (
                                    " Asking for more frames than the batch has stops the run "
                                    "instead of repeating frames."
                                    if not single_frame
                                    else ""
                                )
                            ),
                        )
                        for single_frame in (True, False)
                    ),
                ),
                ReplacementRule(
                    "GetImageRangeFromBatch",
                    cases=tuple(
                        ReplacementCase.build(
                            target,
                            when=ReplacementPredicate.all_of(
                                *(ReplacementPredicate.input_connected(name) for name in wired),
                                *(
                                    (ReplacementPredicate.input_connected("start_index"),)
                                    if wired_start
                                    else ()
                                ),
                                *(
                                    (ReplacementPredicate.value_equals("start_index", -1),)
                                    if saved_tail
                                    else ()
                                ),
                            )
                            if wired or wired_start or saved_tail
                            else None,
                            slot_variants={
                                "pick": "range",
                                **({"mask:pick": "range"} if len(wired) == 2 else {}),
                            },
                            nodes={
                                "count": ReplacementNode("dinkster.utilities.primitive_int"),
                                "info": ReplacementNode("dinkster.image.info"),
                                "start": ReplacementNode("dinkster.utilities.math_expression"),
                                **({"mask": ReplacementNode(target)} if len(wired) == 2 else {}),
                                **(
                                    {}
                                    if wired_start
                                    else {
                                        "saved_start": ReplacementNode(
                                            "dinkster.utilities.primitive_int"
                                        )
                                    }
                                ),
                            },
                            inputs={
                                "stop_if_empty": MappingSource.constant(False),
                                **(
                                    {"mask:stop_if_empty": MappingSource.constant(False)}
                                    if len(wired) == 2
                                    else {}
                                ),
                                "count:value": MappingSource.copy("num_frames"),
                                "info:image": MappingSource.copy(wired[0] if wired else "masks"),
                                "start:expression": MappingSource.constant(
                                    "max(0, c - b) if a == -1 else (c if a < -1 else a)"
                                ),
                                **(
                                    {}
                                    if wired_start
                                    else {"saved_start:value": MappingSource.copy("start_index")}
                                ),
                                **(
                                    {"mask:batch": MappingSource.copy("masks")}
                                    if len(wired) == 2
                                    else {}
                                ),
                            },
                            input_families={
                                "start:values": InputFamilyMapping.from_members(
                                    InputFamilyMember.build(
                                        "a",
                                        inputs={"value": MappingSource.link("start_index")}
                                        if wired_start
                                        else {},
                                    ),
                                    InputFamilyMember.build("b", inputs={}),
                                    InputFamilyMember.build("c", inputs={}),
                                )
                            },
                            links=(
                                ReplacementLink("count:INT", "pick.count"),
                                ReplacementLink("info:image", "batch"),
                                ReplacementLink("info:count", "start:values.c"),
                                ReplacementLink("count:INT", "start:values.b"),
                                ReplacementLink("start:INT", "pick.start"),
                                *(
                                    (
                                        ReplacementLink("count:INT", "mask:pick.count"),
                                        ReplacementLink("start:INT", "mask:pick.start"),
                                    )
                                    if len(wired) == 2
                                    else ()
                                ),
                                *(
                                    ()
                                    if wired_start
                                    else (ReplacementLink("saved_start:INT", "start:values.a"),)
                                ),
                            ),
                            outputs={
                                "batch": "IMAGE" if "images" in wired else "MASK",
                                **({"mask:batch": "MASK"} if len(wired) == 2 else {}),
                            },
                            discard_inputs=tuple(
                                name
                                for name in ("images", "masks")
                                if name not in (wired or ("masks",))
                            ),
                        )
                        for wired, wired_start in (
                            (("images", "masks"), True),
                            (("images", "masks"), False),
                            (("images",), True),
                            (("images",), False),
                            ((), True),
                            ((), False),
                        )
                        for saved_tail in (
                            (True, False) if not wired_start and len(wired) != 2 else (False,)
                        )
                    ),
                    migration=ReplacementMigration(
                        ("start_index", "num_frames", "images", "masks")
                    ),
                    source_body=(
                        _integer("start_index", 0, -1, 4096),
                        _integer("num_frames", 1, 1, 4096),
                        Input("images", TypeExpr.concrete(IMAGE_TYPE), required=False),
                        Input("masks", _MASK, required=False),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("MASK", _MASK),
                    ),
                ),
                ReplacementRule(
                    "GetImagesFromBatchIndexed",
                    cases=(
                        ReplacementCase.build(
                            target,
                            slot_variants={"pick": "indexes"},
                            inputs={
                                "batch": MappingSource.copy("images"),
                                "pick.indexes": MappingSource.copy("indexes"),
                                "stop_if_empty": MappingSource.constant(False),
                            },
                            outputs={"batch": "IMAGE"},
                        ),
                    ),
                    migration=ReplacementMigration(("images", "indexes")),
                    source_body=(
                        Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                        Input(
                            "indexes",
                            TypeExpr.concrete(CORE_STRING),
                            default="0, 1, 2",
                            widget=StringWidget(multiline=True),
                        ),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                    ),
                ),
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
                                "stop_if_empty": MappingSource.constant(False),
                                "stop_if_missing": MappingSource.constant(False),
                            },
                            outputs={"batch": "IMAGE"},
                        ),
                    ),
                    migration=ReplacementMigration(("batch_index", "length")),
                ),
                *(
                    ReplacementRule(
                        source,
                        (
                            ReplacementCase.build(
                                target,
                                slot_variants={"pick": "every nth"},
                                inputs={
                                    "batch": MappingSource.copy(name),
                                    "pick.nth": MappingSource.copy("select_every_nth"),
                                    "pick.offset": MappingSource.copy(skip),
                                    "stop_if_empty": MappingSource.constant(False),
                                },
                                nodes={"info": ReplacementNode.build("dinkster.image.info")},
                                links=(ReplacementLink("batch", "info:image"),),
                                outputs={"batch": output, "info:count": "count"},
                            ),
                        ),
                        migration=ReplacementMigration((name, "select_every_nth", skip)),
                        source_body=(
                            Input(name, TypeExpr.concrete(output)),
                            _integer("select_every_nth", 1, 1, 2**53 - 1),
                            _integer(skip, 0, 0, 2**53 - 1),
                            Output(output, TypeExpr.concrete(output)),
                            Output("count", TypeExpr.concrete(CORE_INT)),
                        ),
                    )
                    for source, name, skip, output in (
                        ("VHS_SelectEveryNthImage", "images", "skip_first_images", "IMAGE"),
                        ("VHS_SelectEveryNthMask", "mask", "skip_first_masks", "MASK"),
                    )
                ),
                *(
                    ReplacementRule(
                        source,
                        (
                            ReplacementCase.build(
                                target,
                                slot_variants={"pick": "indexes"},
                                inputs={
                                    "batch": MappingSource.copy(name),
                                    "pick.indexes": MappingSource.copy("indexes"),
                                    "stop_if_missing": MappingSource.copy("err_if_missing"),
                                    "stop_if_empty": MappingSource.copy("err_if_empty"),
                                },
                                outputs={"batch": output},
                            ),
                        ),
                        migration=ReplacementMigration(
                            (name, "indexes", "err_if_missing", "err_if_empty")
                        ),
                        source_body=(
                            Input(name, TypeExpr.concrete(output)),
                            Input(
                                "indexes",
                                TypeExpr.concrete(CORE_STRING),
                                default="0",
                                widget=StringWidget(),
                            ),
                            *(
                                Input(
                                    flag,
                                    TypeExpr.concrete(CORE_BOOLEAN),
                                    default=True,
                                    widget=BooleanWidget(label_on="true", label_off="false"),
                                )
                                for flag in ("err_if_missing", "err_if_empty")
                            ),
                            Output(output, TypeExpr.concrete(output)),
                        ),
                    )
                    for source, name, output in (
                        ("VHS_SelectImages", "image", "IMAGE"),
                        ("VHS_SelectMasks", "mask", "MASK"),
                    )
                ),
                *(
                    ReplacementRule(
                        source,
                        (
                            ReplacementCase.build(
                                target,
                                slot_variants={"pick": "range", "second:pick": "range"},
                                nodes={
                                    "second": ReplacementNode.build(target),
                                    "index": ReplacementNode.build(
                                        "dinkster.utilities.primitive_int"
                                    ),
                                    **{
                                        helper: ReplacementNode.build("dinkster.image.info")
                                        for helper in ("size", "first_info", "second_info")
                                    },
                                    **{
                                        helper: ReplacementNode.build(
                                            "dinkster.utilities.math_expression"
                                        )
                                        for helper in ("first_count", "second_start")
                                    },
                                },
                                inputs={
                                    "size:image": MappingSource.copy(name),
                                    "index:value": MappingSource.copy("split_index"),
                                    "pick.start": MappingSource.constant(0),
                                    "stop_if_empty": MappingSource.constant(False),
                                    "stop_if_missing": MappingSource.constant(False),
                                    "second:stop_if_empty": MappingSource.constant(False),
                                    "second:stop_if_missing": MappingSource.constant(False),
                                    "second:pick.count": MappingSource.constant(16384),
                                    "first_count:expression": MappingSource.constant(
                                        "max(1, min(b, a if a >= 0 else max(0, b + a)))"
                                    ),
                                    "second_start:expression": MappingSource.constant(
                                        "min(b - 1, a if a >= 0 else max(0, b + a))"
                                    ),
                                },
                                input_families={
                                    f"{helper}:values": InputFamilyMapping.from_members(
                                        *(
                                            InputFamilyMember.build(member, inputs={})
                                            for member in ("a", "b")
                                        )
                                    )
                                    for helper in ("first_count", "second_start")
                                },
                                links=(
                                    ReplacementLink("size:image", "batch"),
                                    ReplacementLink("size:image", "second:batch"),
                                    ReplacementLink("first_count:INT", "pick.count"),
                                    ReplacementLink("second_start:INT", "second:pick.start"),
                                    ReplacementLink("batch", "first_info:image"),
                                    ReplacementLink("second:batch", "second_info:image"),
                                    *(
                                        link
                                        for helper in ("first_count", "second_start")
                                        for link in (
                                            ReplacementLink("size:count", f"{helper}:values.b"),
                                            ReplacementLink("index:INT", f"{helper}:values.a"),
                                        )
                                    ),
                                ),
                                outputs={
                                    "batch": f"{output}_A",
                                    "second:batch": f"{output}_B",
                                    "first_info:count": "A_count",
                                    "second_info:count": "B_count",
                                },
                                warning=(
                                    "With VHS Split Images, Split Masks or Split Latents, "
                                    "an empty side gets one frame here instead."
                                ),
                            ),
                        ),
                        migration=ReplacementMigration((name, "split_index")),
                        source_body=(
                            Input(name, TypeExpr.concrete(output)),
                            _integer("split_index", 0, -(2**53 - 1), 2**53 - 1),
                            Output(f"{output}_A", TypeExpr.concrete(output)),
                            Output("A_count", TypeExpr.concrete(CORE_INT)),
                            Output(f"{output}_B", TypeExpr.concrete(output)),
                            Output("B_count", TypeExpr.concrete(CORE_INT)),
                        ),
                    )
                    for source, name, output in (
                        ("VHS_SplitImages", "images", "IMAGE"),
                        ("VHS_SplitMasks", "mask", "MASK"),
                    )
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        batch: Any,
        pick: Record,
        stop_if_missing: bool = True,
        stop_if_empty: bool = True,
    ) -> Mapping[str, object]:
        size, _, _, mask = media_dimensions(batch)
        if pick.key == "range" and not is_non_cpu_tensor(batch):
            start, count = cast(int, pick["start"]), cast(int, pick["count"])
            if count < 0:
                raise ValueError("count must be non-negative")
            start = start + size if start < 0 else start
            if stop_if_missing and not 0 <= start < size:
                raise ValueError(f'The start "{pick["start"]}" is outside the batch.')
            start = min(max(start, 0), max(0, size - 1))
            stop = min(size, start + count)
            if stop_if_empty and start >= stop:
                raise ValueError("Nothing was selected by the requested range.")
            return cls.outputs(
                batch=record_media_edits(batch, (select_range_edit(start, stop, 1),), is_mask=mask)
            )
        if pick.key == "every nth" and not is_non_cpu_tensor(batch):
            nth, offset = cast(int, pick["nth"]), cast(int, pick["offset"])
            if nth < 1 or offset < 0:
                raise ValueError("nth must be positive and offset must be non-negative")
            start = min(offset, size)
            if stop_if_empty and start >= size:
                raise ValueError("Nothing was selected by the requested interval.")
            return cls.outputs(
                batch=record_media_edits(
                    batch, (select_range_edit(start, size, nth),), is_mask=mask
                )
            )
        torch = importlib.import_module("torch")
        value = materialize_image(batch)
        size = len(value)
        if pick.key == "range":
            start, count = cast(int, pick["start"]), cast(int, pick["count"])
            if count < 0:
                raise ValueError("count must be non-negative")
            start = start + size if start < 0 else start
            if stop_if_missing and not 0 <= start < size:
                raise ValueError(f'The start "{pick["start"]}" is outside the batch.')
            start = min(max(start, 0), max(0, size - 1))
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
            try:
                indexes = _parse_indexes(
                    cast(str | list[int], pick["indexes"]),
                    size=size,
                    skip_missing=not stop_if_missing,
                )
            except (ValueError, IndexError) as exc:
                raise ValueError(f'Could not select "{pick["indexes"]}": {exc}.') from exc
            result = value[indexes]
        elif pick.key == "random":
            count = cast(int, pick["count"])
            if count < 1:
                raise ValueError("input 'pick.count': count must be positive")
            if count > size and stop_if_missing:
                raise ValueError(
                    f"input 'pick.count': Asked for {count}, but the batch has {size}."
                )
            generator = torch.Generator(device="cpu").manual_seed(cast(int, pick["seed"]))
            indexes = torch.randperm(size, generator=generator)[:count].sort().values
            result = value[indexes.to(value.device)]
        else:
            raise ValueError(f"unknown pick: {pick.key}")
        if stop_if_empty and len(result) == 0:
            selection = pick["indexes"] if pick.key == "indexes" else pick.key
            raise ValueError(f'Nothing was selected by "{selection}".')
        return cls.outputs(batch=result.clone())


class EditBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        gaps = ReplacementPredicate.any_of(
            ReplacementPredicate.input_connected("empty_frames_per_image"),
            ReplacementPredicate.not_(
                ReplacementPredicate.value_equals("empty_frames_per_image", 0)
            ),
        )
        spread_losses = (
            (
                ReplacementPredicate.all_of(
                    gaps,
                    ReplacementPredicate.any_of(
                        ReplacementPredicate.input_connected("pad_frame_value"),
                        ReplacementPredicate.not_(
                            ReplacementPredicate.value_equals("pad_frame_value", 0)
                        ),
                    ),
                ),
                "Gap frames are black instead of using the chosen fill.",
            ),
            (
                ReplacementPredicate.all_of(
                    gaps,
                    ReplacementPredicate.any_of(
                        ReplacementPredicate.input_connected("add_after_last"),
                        ReplacementPredicate.value_equals("add_after_last", True),
                    ),
                ),
                "The trailing gap is not kept.",
            ),
            (
                ReplacementPredicate.output_connected("masks"),
                "The mask output is not kept.",
            ),
        )
        return NodeSchema(
            node_type="dinkster.image.edit_batch",
            display_name="Edit Batch",
            category="image/batch",
            body=(
                Input("batch", _MEDIA, accepts_edits=True),
                Choice(
                    "do",
                    options=(
                        Option("insert at indexes", rows=(Input("insert", _MEDIA), Use("indexes"))),
                        Option("replace", rows=(Input("replacement", _MEDIA), Use("indexes"))),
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
                        Option(
                            "drop empty masks",
                            rows=(
                                Input("mask", _MASK),
                                Output("dropped", _MEDIA, own_row=True),
                                Output(
                                    "indexes",
                                    TypeExpr.list_of(TypeExpr.concrete(CORE_INT)),
                                    own_row=True,
                                ),
                            ),
                        ),
                    ),
                    shared=(_indexes(),),
                    default="reverse",
                ),
                replace(
                    batch_resize_section(),
                    label="Details",
                    visible=Formula("do in ['insert at indexes', 'replace']"),
                ),
                Output("batch", _MEDIA),
            ),
            search_terms=(*_SEARCH, "Repeat Image Batch", "RepeatImageBatch", "edit frames"),
            replacements=(
                ReplacementRule(
                    "ShuffleImageBatch",
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            slot_variants={"do": "shuffle", "if_sizes_differ": "stop"},
                            inputs={
                                "batch": MappingSource.copy("images"),
                                "do.seed": MappingSource.copy("seed"),
                            },
                            outputs={"batch": "IMAGE"},
                            warning=(
                                "The shuffled order may differ. "
                                "If the seed changed after each run, it no longer does."
                            ),
                        ),
                    ),
                    migration=ReplacementMigration(("images", "seed")),
                    source_body=(
                        Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                        Input(
                            "seed",
                            TypeExpr.concrete(CORE_INT),
                            default=123,
                            widget=NumberWidget(min=0, max=0xFFFFFFFFFFFFFFFF, step=1),
                            after_run="fixed",
                            seed=True,
                        ),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                    ),
                ),
                ReplacementRule(
                    "PadImageBatchInterleaved",
                    cases=tuple(
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            when=ReplacementPredicate.all_of(
                                *(
                                    predicate
                                    for (predicate, _), enabled in zip(
                                        spread_losses, (fill, trailing, mask), strict=True
                                    )
                                    if enabled
                                )
                            )
                            if fill or trailing or mask
                            else None,
                            slot_variants={"do": "spread", "if_sizes_differ": "stop"},
                            inputs={
                                "batch": MappingSource.copy("images"),
                                "do.gap": MappingSource.copy("empty_frames_per_image"),
                            },
                            outputs={"batch": "images"},
                            discard_inputs=("pad_frame_value", "add_after_last"),
                            warning=" ".join(
                                sentence
                                for (_, sentence), enabled in zip(
                                    spread_losses, (fill, trailing, mask), strict=True
                                )
                                if enabled
                            ),
                        )
                        for fill in (True, False)
                        for trailing in (True, False)
                        for mask in (True, False)
                    ),
                    migration=ReplacementMigration(
                        ("images", "empty_frames_per_image", "pad_frame_value", "add_after_last")
                    ),
                    source_body=(
                        Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                        _integer("empty_frames_per_image", 1, 0, 4096),
                        Input(
                            "pad_frame_value",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=0.0,
                            widget=NumberWidget(min=0, max=1, step=0.01),
                        ),
                        Input(
                            "add_after_last",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                            widget=BooleanWidget(label_on="true", label_off="false"),
                        ),
                        Output("images", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("masks", TypeExpr.concrete(MASK_TYPE)),
                    ),
                ),
                ReplacementRule(
                    "InsertImagesToBatchIndexed",
                    cases=tuple(
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            when=ReplacementPredicate.value_equals("mode", "insert")
                            if mode == "insert"
                            else None,
                            slot_variants={"do": operation, "if_sizes_differ": "stop"},
                            inputs={
                                "batch": MappingSource.copy("original_images"),
                                f"do.{pin}": MappingSource.copy("images_to_insert"),
                                "do.indexes": MappingSource.copy("indexes"),
                            },
                            outputs={"batch": "IMAGE"},
                            warning=(
                                "If there are more positions than replacement frames, "
                                "the frames repeat instead of leaving extra positions unchanged. "
                                "If a position is listed twice, the run stops."
                            )
                            if mode == "replace"
                            else "",
                        )
                        for mode, operation, pin in (
                            ("insert", "insert at indexes", "insert"),
                            ("replace", "replace", "replacement"),
                        )
                    ),
                    migration=ReplacementMigration(
                        ("original_images", "images_to_insert", "indexes", "mode")
                    ),
                    source_body=(
                        Input("original_images", TypeExpr.concrete(IMAGE_TYPE)),
                        Input("images_to_insert", TypeExpr.concrete(IMAGE_TYPE)),
                        Input(
                            "indexes",
                            TypeExpr.concrete(CORE_STRING),
                            default="0, 1, 2",
                            widget=StringWidget(multiline=True),
                        ),
                        Input(
                            "mode",
                            TypeExpr.concrete(CORE_COMBO),
                            default="replace",
                            required=False,
                            widget=ComboWidget((ComboOption("replace"), ComboOption("insert"))),
                        ),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                    ),
                ),
                ReplacementRule(
                    "FilterZeroMasksAndCorrespondingImages",
                    migration=ReplacementMigration(("masks", "original_images")),
                    source_body=(
                        Input("masks", _MASK),
                        Input("original_images", TypeExpr.concrete(IMAGE_TYPE), required=False),
                        Output("non_zero_masks_out", _MASK),
                        Output("non_zero_mask_images_out", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("zero_mask_images_out", TypeExpr.concrete(IMAGE_TYPE)),
                        Output(
                            "zero_mask_images_out_indexes",
                            TypeExpr.list_of(TypeExpr.concrete(CORE_INT)),
                        ),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            when=(
                                ReplacementPredicate.input_connected("original_images")
                                if images
                                else None
                            ),
                            nodes={
                                "info": ReplacementNode.build("dinkster.image.info"),
                                **(
                                    {"images": ReplacementNode.build("dinkster.image.edit_batch")}
                                    if images
                                    else {}
                                ),
                            },
                            slot_variants={
                                "do": "drop empty masks",
                                "if_sizes_differ": "stop",
                                **(
                                    {
                                        "images:do": "drop empty masks",
                                        "images:if_sizes_differ": "stop",
                                    }
                                    if images
                                    else {}
                                ),
                            },
                            inputs={
                                "info:image": MappingSource.copy("masks"),
                                **(
                                    {"images:batch": MappingSource.copy("original_images")}
                                    if images
                                    else {}
                                ),
                            },
                            links=(
                                ReplacementLink("info:image", "batch"),
                                ReplacementLink("info:image", "do.mask"),
                                *(
                                    (ReplacementLink("info:image", "images:do.mask"),)
                                    if images
                                    else ()
                                ),
                            ),
                            outputs={
                                "batch": "non_zero_masks_out",
                                "do.indexes": "zero_mask_images_out_indexes",
                                **(
                                    {
                                        "images:batch": "non_zero_mask_images_out",
                                        "images:do.dropped": "zero_mask_images_out",
                                    }
                                    if images
                                    else {}
                                ),
                            },
                        )
                        for images in (True, False)
                    ),
                ),
                ReplacementRule(
                    "InsertImageBatchByIndexes",
                    migration=ReplacementMigration(
                        ("images", "images_to_insert", "insert_indexes")
                    ),
                    source_body=(
                        Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                        Input("images_to_insert", TypeExpr.concrete(IMAGE_TYPE)),
                        Input("insert_indexes", TypeExpr.wildcard()),
                        Output("images_after_insert", TypeExpr.concrete(IMAGE_TYPE)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            slot_variants={"do": "insert at indexes", "if_sizes_differ": "stop"},
                            inputs={
                                "batch": MappingSource.copy("images"),
                                "do.insert": MappingSource.copy("images_to_insert"),
                                "do.indexes": MappingSource.copy("insert_indexes"),
                            },
                            outputs={"batch": "images_after_insert"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "ImageBatchRepeatInterleaving",
                    migration=ReplacementMigration(("images", "repeats", "mask")),
                    source_body=(
                        Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                        _integer("repeats", 1, 1, 4096),
                        Input("mask", _MASK, required=False),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("MASK", _MASK),
                    ),
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            when=ReplacementPredicate.input_connected("mask"),
                            slot_variants={
                                "do": "repeat",
                                "if_sizes_differ": "stop",
                                "mask:do": "repeat",
                                "mask:if_sizes_differ": "stop",
                            },
                            nodes={
                                "times": ReplacementNode.build("dinkster.utilities.primitive_int"),
                                "mask": ReplacementNode.build("dinkster.image.edit_batch"),
                            },
                            inputs={
                                "batch": MappingSource.copy("images"),
                                "times:value": MappingSource.copy("repeats"),
                                "do.order": MappingSource.constant("each frame"),
                                "mask:batch": MappingSource.copy("mask"),
                                "mask:do.order": MappingSource.constant("each frame"),
                            },
                            links=(
                                ReplacementLink("times:INT", "do.times"),
                                ReplacementLink("times:INT", "mask:do.times"),
                            ),
                            outputs={"batch": "IMAGE", "mask:batch": "MASK"},
                        ),
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            slot_variants={"do": "repeat", "if_sizes_differ": "stop"},
                            inputs={
                                "batch": MappingSource.copy("images"),
                                "do.times": MappingSource.copy("repeats"),
                                "do.order": MappingSource.constant("each frame"),
                            },
                            outputs={"batch": "IMAGE"},
                            warning=(
                                "Without a mask input, the generated first-copy mask is not kept."
                            ),
                        ),
                    ),
                ),
                ReplacementRule(
                    "ReverseImageBatch",
                    cases=(
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            slot_variants={"do": "reverse", "if_sizes_differ": "stop"},
                            inputs={"batch": MappingSource.copy("images")},
                            outputs={"batch": "IMAGE"},
                        ),
                    ),
                    migration=ReplacementMigration(("images",)),
                    source_body=(
                        Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                        Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                    ),
                ),
                ReplacementRule(
                    "RepeatImageBatch",
                    (
                        ReplacementCase.build(
                            "dinkster.image.edit_batch",
                            slot_variants={"do": "repeat", "if_sizes_differ": "stop"},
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
                *(
                    ReplacementRule(
                        source,
                        (
                            ReplacementCase.build(
                                "dinkster.image.edit_batch",
                                slot_variants={"do": "repeat", "if_sizes_differ": "stop"},
                                inputs={
                                    "batch": MappingSource.copy(name),
                                    "do.times": MappingSource.copy("multiply_by"),
                                    "do.order": MappingSource.constant("whole batch"),
                                },
                                nodes={"info": ReplacementNode.build("dinkster.image.info")},
                                links=(ReplacementLink("batch", "info:image"),),
                                outputs={"batch": output, "info:count": "count"},
                            ),
                        ),
                        migration=ReplacementMigration((name, "multiply_by")),
                        source_body=(
                            Input(name, TypeExpr.concrete(output)),
                            _integer("multiply_by", 1, 1, 2**53 - 1),
                            Output(output, TypeExpr.concrete(output)),
                            Output("count", TypeExpr.concrete(CORE_INT)),
                        ),
                    )
                    for source, name, output in (
                        ("VHS_DuplicateImages", "images", "IMAGE"),
                        ("VHS_DuplicateMasks", "mask", "MASK"),
                    )
                ),
            ),
        )

    @classmethod
    def execute(
        cls, *, batch: Any, do: Record, if_sizes_differ: Record | None = None
    ) -> Mapping[str, object]:
        if not is_non_cpu_tensor(batch):
            if do.key == "reverse":
                _, _, _, mask = media_dimensions(batch)
                return cls.outputs(batch=record_media_edits(batch, (reverse_edit(),), is_mask=mask))
            if do.key == "repeat":
                times = cast(int, do["times"])
                if times < 1:
                    raise ValueError("times must be positive")
                order = do["order"]
                if order not in ("each frame", "whole batch"):
                    raise ValueError("unknown repeat order")
                _, _, _, mask = media_dimensions(batch)
                edit_order = "each_frame" if order == "each frame" else "whole_batch"
                return cls.outputs(
                    batch=record_media_edits(
                        batch, (repeat_edit(times, order=edit_order),), is_mask=mask
                    )
                )
        torch = importlib.import_module("torch")
        value = materialize_image(batch)
        size = len(value)
        if do.key == "insert at indexes":
            insert = materialize_image(do["insert"])
            if insert.ndim != value.ndim:
                raise ValueError("inserted frames must have the same kind")
            value, insert = match_media_sizes([value, insert], if_sizes_differ)
            if value.ndim == 4:
                value, insert = match_image_channels(
                    [value, insert], kind="join", node="Edit Batch"
                )
            indexes = _parse_indexes(cast(str | list[int], do["indexes"]))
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
                result[indexes] = match_batch_counts([insert], count=len(indexes))[0]
        elif do.key == "replace":
            replacement = materialize_image(do["replacement"])
            if replacement.ndim != value.ndim:
                raise ValueError("input 'do.replacement': frames must have the same kind")
            value, replacement = match_media_sizes([value, replacement], if_sizes_differ)
            if value.ndim == 4:
                value, replacement = match_image_channels(
                    [value, replacement], kind="join", node="Edit Batch"
                )
            try:
                indexes = _parse_indexes(cast(str | list[int], do["indexes"]))
                indexes = [index + size if index < 0 else index for index in indexes]
                if any(not 0 <= index < size for index in indexes):
                    raise IndexError("an index is outside the batch")
            except (ValueError, IndexError) as exc:
                raise ValueError(f"input 'do.indexes': {exc}") from exc
            if len(set(indexes)) != len(indexes):
                raise ValueError("input 'do.indexes': a position is given twice")
            if indexes and not len(replacement):
                raise ValueError("input 'do.replacement': replacement needs at least one frame")
            result = value.clone()
            if indexes:
                result[indexes] = match_batch_counts([replacement], count=len(indexes))[0]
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
            keep = mask.flatten(1).ne(0).any(dim=1)
            return cls.outputs(
                batch=value[keep.to(value.device)],
                do={
                    "dropped": value[(~keep).to(value.device)],
                    "indexes": (~keep).nonzero().flatten().tolist(),
                },
            )
        else:
            raise ValueError(f"unknown batch edit: {do.key}")
        return cls.outputs(batch=result)
