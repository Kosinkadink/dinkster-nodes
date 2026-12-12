"""Image and video latent selection, geometry and composition."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    LATENT_TYPE,
    MASK_TYPE,
    VAE_TYPE,
    BooleanWidget,
    Choice,
    ComboOption,
    ComboWidget,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    Node,
    NodeSchema,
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
    ValueTransform,
    initialize_inference_process,
    materialize_image,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import batch_count_input, match_batch_counts, resize_spatial

from .scale import latent_scale

_LATENT = TypeExpr.concrete(LATENT_TYPE)
_SAMPLES = Input("samples", _LATENT, label="latent")
_VAE = Input("vae", TypeExpr.concrete(VAE_TYPE), required=False)
_UPSCALE_METHODS = ("nearest-exact", "bilinear", "area", "bicubic", "bislerp")


def _integer(name: str, default: int, minimum: int, maximum: int, step: int = 1) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_INT),
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def float_input(name: str, default: float, minimum: float, maximum: float) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_FLOAT),
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=0.01),
    )


def _combo(name: str, options: tuple[str, ...]) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_COMBO),
        default=options[0],
        widget=ComboWidget(tuple(ComboOption(value) for value in options)),
    )


def _schema(
    node_type: str, display_name: str, body: tuple[Any, ...], category: str = "model/latent"
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        body=(*body, Output("LATENT", _LATENT)),
    )


def replacement(schema: NodeSchema, source: str, inputs: Mapping[str, MappingSource]) -> NodeSchema:
    mappings = dict(inputs)
    choices: dict[str, str] = {}
    for row in schema.body:
        if not isinstance(row, Choice) or row.id not in mappings:
            continue
        selection = mappings.pop(row.id)
        key = cast(str, selection.value)
        choices[row.id] = key
        option = next(option for option in row.options if option.key == key)
        for field in option.rows:
            if isinstance(field, Input) and field.id in mappings:
                mappings[f"{row.id}.{field.id}"] = mappings.pop(field.id)
    return replace(
        schema,
        search_terms=(*schema.search_terms, source),
        replacements=(
            *schema.replacements,
            ReplacementRule(
                from_type=source,
                cases=(
                    ReplacementCase.build(
                        schema.node_type,
                        inputs=mappings,
                        slot_variants=choices,
                        outputs={"LATENT": "LATENT"},
                    ),
                ),
            ),
        ),
    )


class EmptyLatentImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            _schema(
                "dinkster.latent.empty_latent_image",
                "Empty Latent Image",
                (
                    _integer("width", 1024, 16, 16384, 8),
                    _integer("height", 1024, 16, 16384, 8),
                    _integer("batch_size", 1, 1, 4096),
                ),
            ),
            "EmptyLatentImage",
        )
        presets = (
            ("512 x 512 (1:1)", 512, 512),
            ("768 x 512 (1.5:1)", 768, 512),
            ("960 x 512 (1.875:1)", 960, 512),
            ("1024 x 512 (2:1)", 1024, 512),
            ("1024 x 576 (1.778:1)", 1024, 576),
            ("1536 x 640 (2.4:1)", 1536, 640),
            ("1344 x 768 (1.75:1)", 1344, 768),
            ("1216 x 832 (1.46:1)", 1216, 832),
            ("1152 x 896 (1.286:1)", 1152, 896),
            ("1024 x 1024 (1:1)", 1024, 1024),
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "EmptyLatentImagePresets",
                    migration=ReplacementMigration(("dimensions", "invert", "batch_size")),
                    source_body=(
                        _combo("dimensions", tuple(name for name, _, _ in presets)),
                        Input(
                            "invert",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        _integer("batch_size", 1, 1, 4096),
                        Output("Latent", _LATENT),
                        Output("Width", TypeExpr.concrete(CORE_INT)),
                        Output("Height", TypeExpr.concrete(CORE_INT)),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("dimensions")
                                ),
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("invert")
                                ),
                                ReplacementPredicate.value_equals("dimensions", name),
                                ReplacementPredicate.value_equals("invert", invert),
                            ),
                            nodes={
                                key: ReplacementNode("dinkster.utilities.primitive_int")
                                for key in ("width", "height")
                            },
                            inputs={
                                "width": MappingSource.constant(h if invert else w),
                                "height": MappingSource.constant(w if invert else h),
                                "batch_size": MappingSource.copy("batch_size"),
                                "width:value": MappingSource.constant(h if invert else w),
                                "height:value": MappingSource.constant(w if invert else h),
                            },
                            outputs={
                                "LATENT": "Latent",
                                "width:INT": "Width",
                                "height:INT": "Height",
                            },
                        )
                        for name, w, h in presets
                        for invert in (False, True)
                    )
                    + (ReplacementCase.build("EmptyLatentImagePresets"),),
                ),
                ReplacementRule(
                    "EmptyLatentImageCustomPresets",
                    migration=ReplacementMigration(("dimensions", "invert", "batch_size")),
                    source_body=(
                        Input("dimensions", TypeExpr.concrete(CORE_COMBO), widget=ComboWidget(())),
                        Input(
                            "invert",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        _integer("batch_size", 1, 1, 4096),
                        Output("Latent", _LATENT),
                        Output("Width", TypeExpr.concrete(CORE_INT)),
                        Output("Height", TypeExpr.concrete(CORE_INT)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            nodes={
                                side: ReplacementNode("dinkster.utilities.primitive_int")
                                for side in ("width", "height")
                            },
                            inputs={
                                "batch_size": MappingSource.copy("batch_size"),
                                "width:value": MappingSource.constant(1024),
                                "height:value": MappingSource.constant(1024),
                            },
                            links=tuple(
                                ReplacementLink(f"{side}:INT", side) for side in ("width", "height")
                            ),
                            outputs={
                                "LATENT": "Latent",
                                "width:INT": "Width",
                                "height:INT": "Height",
                            },
                            warning="The preset size is not preserved; set the width and height.",
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, width: int, height: int, batch_size: int = 1) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        samples = torch.zeros(
            [batch_size, 4, height // 8, width // 8],
            device=management.intermediate_device(),
            dtype=management.intermediate_dtype(),
        )
        return cls.outputs(LATENT={"samples": samples, "downscale_ratio_spacial": 8})


class ResizeLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.latent.resize_latent",
            "Resize Latent",
            (
                _SAMPLES,
                _VAE,
                Choice(
                    "to",
                    default="scale",
                    options=(
                        Option("scale", rows=(float_input("scale", 1.5, 0.01, 16),)),
                        Option(
                            "size",
                            label="size",
                            rows=(
                                _integer("width", 512, 0, 16384),
                                _integer("height", 512, 0, 16384),
                            ),
                        ),
                        Option("megapixels", rows=(float_input("megapixels", 1, 0.01, 256),)),
                        Option(
                            "longest_side",
                            label="longest side",
                            rows=(_integer("longest_side", 1024, 1, 16384),),
                        ),
                    ),
                ),
                _integer("multiple_of", 1, 1, 1024),
                Section(
                    "details",
                    label="Details",
                    collapsed=True,
                    rows=(
                        _combo("method", _UPSCALE_METHODS),
                        _combo("crop", ("disabled", "center")),
                    ),
                ),
            ),
        )
        schema = replacement(
            schema,
            "LatentUpscale",
            {
                "samples": MappingSource.copy("samples"),
                "to": MappingSource.constant("size"),
                "width": MappingSource.copy("width"),
                "height": MappingSource.copy("height"),
                "method": MappingSource.copy("upscale_method"),
                "crop": MappingSource.copy("crop"),
            },
        )
        return replacement(
            schema,
            "LatentUpscaleBy",
            {
                "samples": MappingSource.copy("samples"),
                "to": MappingSource.constant("scale"),
                "scale": MappingSource.copy("scale_by"),
                "method": MappingSource.copy("upscale_method"),
            },
        )

    @classmethod
    def execute(
        cls,
        *,
        samples: Any,
        to: Record,
        vae: Any = None,
        multiple_of: int = 1,
        method: str = "nearest-exact",
        crop: str = "disabled",
    ) -> Mapping[str, object]:
        latent = materialize_latent(samples)
        source = latent["samples"]
        h, w = source.shape[-2:]
        values = cast(Mapping[str, Any], to)
        spatial, _ = latent_scale(latent, vae, pixels=to.key != "scale")
        if to.key == "scale":
            unit = spatial or 1
            scale = float(values["scale"])
            width, height = w * unit * scale, h * unit * scale
        else:
            assert spatial is not None
            unit = spatial
            if to.key == "size":
                width, height = float(values["width"]), float(values["height"])
                if width == 0 and height == 0:
                    return cls.outputs(LATENT=latent)
                width = width or w * height / h
                height = height or h * width / w
            elif to.key == "megapixels":
                factor = math.sqrt(float(values["megapixels"]) * 1_000_000 / (w * h))
                width, height = w * factor, h * factor
            else:
                factor = float(values["longest_side"]) / max(w, h)
                width, height = w * factor, h * factor
        multiple = math.lcm(int(unit), multiple_of)
        width = max(multiple, round(width / multiple) * multiple) // unit
        height = max(multiple, round(height / multiple) * multiple) // unit
        result = latent.copy()
        if spatial is not None:
            result["downscale_ratio_spacial"] = spatial
        result["samples"] = importlib.import_module("dinkster_inference.utils").common_upscale(
            source, int(width), int(height), method, crop
        )
        return cls.outputs(LATENT=result)


def _parse_indexes(text: str, *, size: int, skip_missing: bool) -> list[int]:
    indexes: list[int] = []
    try:
        for token in text.split(","):
            token = token.strip()
            if not token:
                continue
            if ":" not in token:
                index = int(token)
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
            # Clip to valid positions without changing the range's phase.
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


class PickFromLatentBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.latent.pick_from_latent_batch",
            "Pick from Latent Batch",
            (
                _SAMPLES,
                Choice(
                    "pick",
                    default="range",
                    options=(
                        Option(
                            "range",
                            label="range",
                            rows=(
                                _integer("start", 0, -16384, 16384),
                                _integer("count", 1, 1, 16384),
                            ),
                        ),
                        Option(
                            "every_nth",
                            label="every nth",
                            rows=(_integer("nth", 2, 1, 16384), _integer("offset", 0, 0, 16384)),
                        ),
                        Option(
                            "indexes",
                            label="indexes",
                            rows=(
                                Input(
                                    "indexes",
                                    TypeExpr.concrete(CORE_STRING),
                                    default="0",
                                    widget=StringWidget(multiline=False),
                                    tooltip=(
                                        "Positions start at 0; "
                                        "negative positions count from the end. "
                                        "Ranges use start:end:step, excluding end; "
                                        "open bounds mean start/end of batch. "
                                        "For example: 0, 2, 5:10:2."
                                    ),
                                ),
                            ),
                        ),
                    ),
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
            ),
        )
        schema = replacement(
            schema,
            "LatentFromBatch",
            {
                "samples": MappingSource.copy("samples"),
                "pick": MappingSource.constant("range"),
                "start": MappingSource.copy("batch_index"),
                "count": MappingSource.copy("length"),
            },
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "GetLatentsFromBatchIndexed",
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.any_of(
                                ReplacementPredicate.input_connected("latent_format"),
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.value_equals("latent_format", "BCHW")
                                ),
                            )
                            if video
                            else None,
                            slot_variants={"pick": "indexes"},
                            inputs={
                                "samples": MappingSource.copy("latents"),
                                "pick.indexes": MappingSource.copy("indexes"),
                                "stop_if_empty": MappingSource.constant(False),
                            },
                            outputs={"LATENT": "LATENT"},
                            discard_inputs=("latent_format",),
                            warning="Video latent frames are picked by batch instead of by frame."
                            if video
                            else "",
                        )
                        for video in (True, False)
                    ),
                    migration=ReplacementMigration(("latents", "indexes", "latent_format")),
                    source_body=(
                        Input("latents", _LATENT),
                        Input(
                            "indexes",
                            TypeExpr.concrete(CORE_STRING),
                            default="0, 1, 2",
                            widget=StringWidget(multiline=True),
                        ),
                        _combo("latent_format", ("BCHW", "BTCHW", "BCTHW")),
                        Output("LATENT", _LATENT),
                    ),
                ),
                ReplacementRule(
                    "VHS_SelectLatents",
                    (
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"pick": "indexes"},
                            inputs={
                                "samples": MappingSource.copy("latent"),
                                "pick.indexes": MappingSource.copy("indexes"),
                                "stop_if_missing": MappingSource.copy("err_if_missing"),
                                "stop_if_empty": MappingSource.copy("err_if_empty"),
                            },
                            outputs={"LATENT": "LATENT"},
                        ),
                    ),
                    migration=ReplacementMigration(
                        ("latent", "indexes", "err_if_missing", "err_if_empty")
                    ),
                    source_body=(
                        Input("latent", _LATENT),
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
                        Output("LATENT", _LATENT),
                    ),
                ),
                ReplacementRule(
                    from_type="VHS_SelectEveryNthLatent",
                    migration=ReplacementMigration(
                        ("latents", "select_every_nth", "skip_first_latents")
                    ),
                    source_body=(
                        Input("latents", _LATENT),
                        _integer("select_every_nth", 1, 1, 2**53 - 1),
                        _integer("skip_first_latents", 0, 0, 2**53 - 1),
                        Output("LATENT", _LATENT),
                        Output("count", TypeExpr.concrete(CORE_INT)),
                    ),
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"pick": "every_nth"},
                            inputs={
                                "samples": MappingSource.copy("latents"),
                                "pick.nth": MappingSource.copy("select_every_nth"),
                                "pick.offset": MappingSource.copy("skip_first_latents"),
                            },
                            nodes={
                                "info": ReplacementNode.build("dinkster.latent.get_latent_size")
                            },
                            links=(ReplacementLink("LATENT", "info:latent"),),
                            outputs={"LATENT": "LATENT", "info:batch_size": "count"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "VHS_SplitLatents",
                    (
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={
                                "pick": "range",
                                "fanout:pick": "range",
                                "second:pick": "range",
                            },
                            nodes={
                                "fanout": ReplacementNode.build(schema.node_type),
                                "second": ReplacementNode.build(schema.node_type),
                                "index": ReplacementNode.build("dinkster.utilities.primitive_int"),
                                **{
                                    helper: ReplacementNode.build("dinkster.latent.get_latent_size")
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
                                "fanout:samples": MappingSource.copy("latents"),
                                "fanout:pick.start": MappingSource.constant(0),
                                "fanout:pick.count": MappingSource.constant(16384),
                                "index:value": MappingSource.copy("split_index"),
                                "pick.start": MappingSource.constant(0),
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
                                ReplacementLink("fanout:LATENT", "size:latent"),
                                ReplacementLink("fanout:LATENT", "samples"),
                                ReplacementLink("fanout:LATENT", "second:samples"),
                                ReplacementLink("first_count:INT", "pick.count"),
                                ReplacementLink("second_start:INT", "second:pick.start"),
                                ReplacementLink("LATENT", "first_info:latent"),
                                ReplacementLink("second:LATENT", "second_info:latent"),
                                *(
                                    link
                                    for helper in ("first_count", "second_start")
                                    for link in (
                                        ReplacementLink("size:batch_size", f"{helper}:values.b"),
                                        ReplacementLink("index:INT", f"{helper}:values.a"),
                                    )
                                ),
                            ),
                            outputs={
                                "LATENT": "LATENT_A",
                                "second:LATENT": "LATENT_B",
                                "first_info:batch_size": "A_count",
                                "second_info:batch_size": "B_count",
                            },
                            warning=(
                                "With VHS Split Images, Split Masks or Split Latents, "
                                "an empty side gets one frame here instead."
                            ),
                        ),
                    ),
                    migration=ReplacementMigration(("latents", "split_index")),
                    source_body=(
                        Input("latents", _LATENT),
                        _integer("split_index", 0, -(2**53 - 1), 2**53 - 1),
                        Output("LATENT_A", _LATENT),
                        Output("A_count", TypeExpr.concrete(CORE_INT)),
                        Output("LATENT_B", _LATENT),
                        Output("B_count", TypeExpr.concrete(CORE_INT)),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        samples: Any,
        pick: Record,
        stop_if_missing: bool = True,
        stop_if_empty: bool = True,
    ) -> Mapping[str, object]:
        latent = materialize_latent(samples)
        source = latent["samples"]
        size = source.shape[0]
        values = cast(Mapping[str, Any], pick)
        if pick.key == "range":
            start, count = int(values["start"]), int(values["count"])
            start = max(0, min(size - 1, start + size if start < 0 else start))
            indices = list(range(start, min(size, start + count)))
        elif pick.key == "every_nth":
            indices = list(range(int(values["offset"]), size, int(values["nth"])))
        else:
            try:
                indices = _parse_indexes(
                    str(values["indexes"]), size=size, skip_missing=not stop_if_missing
                )
            except (ValueError, IndexError) as exc:
                raise ValueError(f'Could not select "{values["indexes"]}": {exc}.') from exc
        if stop_if_empty and not indices:
            selection = values["indexes"] if pick.key == "indexes" else pick.key
            raise ValueError(f'Nothing was selected by "{selection}".')
        if pick.key != "indexes" and any(index < 0 or index >= size for index in indices):
            raise ValueError(f"Pick at least one index between {-size} and {size - 1}.")
        result = latent.copy()
        result["samples"] = source[indices].clone()
        if "noise_mask" in latent:
            mask = match_batch_counts([latent["noise_mask"]], count=size)[0]
            result["noise_mask"] = mask[indices].clone()
        batch = latent.get("batch_index", list(range(size)))
        result["batch_index"] = [batch[index] for index in indices]
        return cls.outputs(LATENT=result)


class RepeatLatentBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            _schema(
                "dinkster.latent.repeat_latent_batch",
                "Repeat Latent Batch",
                (_SAMPLES, _integer("amount", 1, 1, 64)),
                "model/latent/batch",
            ),
            "RepeatLatentBatch",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "VHS_DuplicateLatents",
                    tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.input_connected("multiply_by")
                            if wired
                            else (
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.value_present("multiply_by"),
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.any_of(
                                            *(
                                                ReplacementPredicate.value_equals(
                                                    "multiply_by", amount
                                                )
                                                for amount in range(1, 65)
                                            )
                                        )
                                    ),
                                )
                                if capped
                                else None
                            ),
                            inputs={
                                "samples": MappingSource.copy("latents"),
                                "amount:expression": MappingSource.constant("min(a, 64)"),
                                **(
                                    {}
                                    if wired
                                    else {"number:value": MappingSource.from_value("multiply_by")}
                                ),
                            },
                            nodes={
                                "amount": ReplacementNode.build(
                                    "dinkster.utilities.math_expression"
                                ),
                                "info": ReplacementNode.build("dinkster.latent.get_latent_size"),
                                **(
                                    {}
                                    if wired
                                    else {
                                        "number": ReplacementNode.build(
                                            "dinkster.utilities.primitive_int"
                                        )
                                    }
                                ),
                            },
                            input_families={
                                "amount:values": InputFamilyMapping.from_members(
                                    InputFamilyMember.build(
                                        "a",
                                        inputs={"value": MappingSource.link("multiply_by")}
                                        if wired
                                        else {},
                                    ),
                                ),
                            },
                            links=(
                                ReplacementLink("amount:INT", "amount"),
                                ReplacementLink("LATENT", "info:latent"),
                                *(
                                    ()
                                    if wired
                                    else (ReplacementLink("number:INT", "amount:values.a"),)
                                ),
                            ),
                            outputs={"LATENT": "LATENT", "info:batch_size": "count"},
                            warning="Repeats above 64 were cut to 64." if capped else "",
                        )
                        for wired, capped in ((True, False), (False, True), (False, False))
                    ),
                    migration=ReplacementMigration(("latents", "multiply_by")),
                    source_body=(
                        Input("latents", _LATENT),
                        _integer("multiply_by", 1, 1, 2**53 - 1),
                        Output("LATENT", _LATENT),
                        Output("count", TypeExpr.concrete(CORE_INT)),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, samples: dict[str, Any], amount: int) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        result = samples.copy()
        source = samples["samples"]
        result["samples"] = source.repeat((amount,) + (1,) * (source.ndim - 1))
        if "noise_mask" in samples and samples["noise_mask"].shape[0] > 1:
            mask = samples["noise_mask"]
            result["noise_mask"] = mask.repeat((amount,) + (1,) * (mask.ndim - 1))
        if "batch_index" in samples:
            indices = samples["batch_index"]
            offset = max(indices) - min(indices) + 1
            result["batch_index"] = indices + [
                value + repetition * offset for repetition in range(1, amount) for value in indices
            ]
        return cls.outputs(LATENT=result)


class TransformLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _schema(
            "dinkster.latent.transform_latent",
            "Transform Latent",
            (
                _SAMPLES,
                _combo("flip", ("none", "horizontal", "vertical")),
                _combo("rotate", ("none", "90 degrees", "180 degrees", "270 degrees")),
            ),
        )
        schema = replacement(
            schema,
            "LatentFlip",
            {
                "samples": MappingSource.copy("samples"),
                "flip": MappingSource.from_value(
                    "flip_method",
                    ValueTransform.enum_rename(
                        {"x-axis: vertically": "vertical", "y-axis: horizontally": "horizontal"}
                    ),
                ),
            },
        )
        return replacement(
            schema,
            "LatentRotate",
            {
                "samples": MappingSource.copy("samples"),
                "rotate": MappingSource.copy("rotation"),
            },
        )

    @classmethod
    def execute(
        cls, *, samples: Any, flip: str = "none", rotate: str = "none"
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        result = materialize_latent(samples).copy()
        turns = ("none", "90 degrees", "180 degrees", "270 degrees").index(rotate)
        for key in ("samples", "noise_mask"):
            if key not in result:
                continue
            tensor = result[key]
            if flip != "none":
                tensor = torch.flip(tensor, dims=[-1 if flip == "horizontal" else -2])
            result[key] = torch.rot90(tensor, k=-turns, dims=(-2, -1))
        return cls.outputs(LATENT=result)


class SetLatentNoiseMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.latent.set_latent_noise_mask",
                "Set Latent Noise Mask",
                (
                    _SAMPLES,
                    Input("mask", TypeExpr.concrete(MASK_TYPE)),
                    Section(
                        "details",
                        label="Details",
                        collapsed=True,
                        rows=(batch_count_input(fixed_count=True),),
                    ),
                ),
            ),
            "SetLatentNoiseMask",
        )

    @classmethod
    def execute(
        cls, *, samples: dict[str, Any], mask: Any, if_counts_differ: str = "repeat the last"
    ) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        mask = materialize_image(mask)
        result = samples.copy()
        mask = match_batch_counts([mask], if_counts_differ, count=samples["samples"].shape[0])[0]
        result["noise_mask"] = mask.reshape((-1, 1, mask.shape[-2], mask.shape[-1]))
        return cls.outputs(LATENT=result)


class LatentCrop(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.latent.latent_crop",
                "Crop Latent",
                (
                    _SAMPLES,
                    _VAE,
                    _integer("width", 512, 1, 16384),
                    _integer("height", 512, 1, 16384),
                    _integer("x", 0, 0, 16384),
                    _integer("y", 0, 0, 16384),
                ),
                "model/latent/transform",
            ),
            "LatentCrop",
        )

    @classmethod
    def execute(
        cls, *, samples: Any, width: int, height: int, x: int, y: int, vae: Any = None
    ) -> Mapping[str, object]:
        latent = materialize_latent(samples)
        spatial, _ = latent_scale(latent, vae, pixels=True)
        assert spatial is not None
        source = latent["samples"]
        x, y = min(x // spatial, source.shape[-1] - 1), min(y // spatial, source.shape[-2] - 1)
        result = latent.copy()
        result["downscale_ratio_spacial"] = spatial
        result["samples"] = source[
            ..., y : y + max(1, height // spatial), x : x + max(1, width // spatial)
        ]
        return cls.outputs(LATENT=result)


class LatentComposite(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            _schema(
                "dinkster.latent.latent_composite",
                "Latent Composite",
                (
                    Input("samples_to", _LATENT, label="destination"),
                    Input("samples_from", _LATENT, label="source"),
                    _VAE,
                    _integer("x", 0, 0, 16384),
                    _integer("y", 0, 0, 16384),
                    Input("mask", TypeExpr.concrete(MASK_TYPE), required=False),
                    Section(
                        "details",
                        label="Details",
                        collapsed=True,
                        rows=(
                            batch_count_input(fixed_count=True),
                            _integer("feather", 0, 0, 16384),
                            Input(
                                "resize_source",
                                TypeExpr.concrete(CORE_BOOLEAN),
                                default=False,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                ),
            ),
            "LatentComposite",
        )
        return replacement(
            schema,
            "LatentCompositeMasked",
            {
                "samples_to": MappingSource.copy("destination"),
                "samples_from": MappingSource.copy("source"),
                "mask": MappingSource.copy("mask"),
                "x": MappingSource.copy("x"),
                "y": MappingSource.copy("y"),
                "resize_source": MappingSource.copy("resize_source"),
            },
        )

    @classmethod
    def execute(
        cls,
        *,
        samples_to: Any,
        samples_from: Any,
        x: int = 0,
        y: int = 0,
        mask: Any = None,
        feather: int = 0,
        resize_source: bool = False,
        vae: Any = None,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        destination, source = materialize_latent(samples_to), materialize_latent(samples_from)
        spatial, _ = latent_scale(destination, vae, pixels=True)
        assert spatial is not None
        target, tensor = destination["samples"], source["samples"]
        if target.shape[1:-2] != tensor.shape[1:-2]:
            raise ValueError("Latent channels and frame counts must match to composite them.")
        if resize_source:
            tensor = resize_spatial(
                tensor,
                target.shape[-2:],
                Record(
                    "resize to the first",
                    {
                        "method": "bilinear",
                        "fit": "fill and crop",
                        "antialias": False,
                    },
                ),
            )
        x, y = x // spatial, y // spatial
        width, height = (
            min(tensor.shape[-1], target.shape[-1] - x),
            min(tensor.shape[-2], target.shape[-2] - y),
        )
        result = destination.copy()
        result["downscale_ratio_spacial"] = spatial
        output = target.clone()
        if width <= 0 or height <= 0:
            return cls.outputs(LATENT=result)
        batch = target.shape[0]
        tensor = match_batch_counts([tensor], if_counts_differ, count=batch)[0].to(target)
        if mask is None:
            alpha = torch.ones(
                (batch, 1, *tensor.shape[-2:]), device=target.device, dtype=target.dtype
            )
        else:
            alpha = materialize_image(mask).to(target)
            alpha = resize_spatial(
                alpha.reshape(-1, 1, *alpha.shape[-2:]),
                tensor.shape[-2:],
                Record(
                    "resize to the first",
                    {
                        "method": "bilinear",
                        "fit": "stretch",
                        "antialias": False,
                    },
                ),
                mask=True,
            )
            alpha = match_batch_counts([alpha], if_counts_differ, count=batch)[0]
        alpha = alpha[..., :height, :width].clone()
        feather = min(feather // spatial, width, height)
        for i in range(feather):
            strength = (i + 1) / feather
            if y:
                alpha[..., i : i + 1, :] *= strength
            if y + height < target.shape[-2]:
                alpha[..., height - 1 - i : height - i, :] *= strength
            if x:
                alpha[..., :, i : i + 1] *= strength
            if x + width < target.shape[-1]:
                alpha[..., :, width - 1 - i : width - i] *= strength
        if target.ndim == 5:
            alpha = alpha.unsqueeze(2)
        region = output[..., y : y + height, x : x + width]
        region.copy_(tensor[..., :height, :width] * alpha + region * (1 - alpha))
        result["samples"] = output
        return cls.outputs(LATENT=result)
