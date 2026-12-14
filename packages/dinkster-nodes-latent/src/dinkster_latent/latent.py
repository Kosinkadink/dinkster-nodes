"""Image and video latent selection, geometry and composition."""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping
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
    Formula,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    MultiStreamLatent,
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
from dinkster_pack_helpers.latent_description import (
    latent_kind_facts,
    latent_metadata,
    select_temporal_description,
)
from dinkster_pack_helpers.latent_scale import latent_scale

_LATENT = TypeExpr.concrete(LATENT_TYPE)
_SAMPLES = Input("samples", _LATENT, label="latent")
_VAE = Input("vae", TypeExpr.concrete(VAE_TYPE), required=False)
_UPSCALE_METHODS = ("nearest-exact", "bilinear", "area", "bicubic", "bislerp")


def _edit_video_stream(
    latent: dict[str, Any], edit: Callable[..., Mapping[str, object]], **inputs: Any
) -> dict[str, Any]:
    streams = cast(MultiStreamLatent[Any], latent["samples"])
    if "video" not in streams.roles:
        return latent.copy()
    metadata = latent.get("stream_metadata", {})
    video = {**metadata.get("video", {}), "samples": streams.by_role("video")}
    masks = latent.get("noise_mask")
    if masks is not None:
        video["noise_mask"] = masks.by_role("video")
    edited = cast(Mapping[str, Any], edit(samples=video, **inputs)["LATENT"])
    result = latent.copy()
    result["samples"] = streams.replace("video", edited["samples"])
    result["stream_metadata"] = {
        **metadata,
        "video": {**metadata.get("video", {}), **latent_metadata(edited)},
    }
    if "noise_mask" in edited:
        if masks is None:
            masks = MultiStreamLatent[Any].from_pairs(
                (
                    stream.role,
                    edited["noise_mask"]
                    if stream.role == "video"
                    else stream.payload.new_ones(
                        (stream.payload.shape[0], 1, *stream.payload.shape[2:])
                    ),
                )
                for stream in streams.streams
            )
        result["noise_mask"] = masks.replace("video", edited["noise_mask"])
    return result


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
    node_type: str,
    display_name: str,
    body: tuple[Any, ...],
    category: str = "model/latent",
    *,
    declared_facts: Mapping[str, Formula],
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        body=(*body, Output("LATENT", _LATENT, declared_facts=declared_facts)),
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
                declared_facts={"latent_kind": Formula('"picture"')},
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
        return cls.outputs(
            LATENT={
                "samples": samples,
                "downscale_ratio_spacial": 8,
                "description": {"kind": "picture"},
            }
        )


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
            declared_facts=latent_kind_facts("samples"),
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
        if isinstance(source, MultiStreamLatent):
            return cls.outputs(
                LATENT=_edit_video_stream(
                    latent,
                    cls.execute,
                    to=to,
                    vae=vae,
                    multiple_of=multiple_of,
                    method=method,
                    crop=crop,
                )
            )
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
        upscale = importlib.import_module("dinkster_inference.utils").common_upscale
        result["samples"] = upscale(source, int(width), int(height), method, crop)
        mask = latent.get("noise_mask")
        if (
            crop == "center"
            and latent.get("description", {}).get("kind") == "video"
            and mask is not None
            and mask.shape[-2:] != (1, 1)
        ):
            mask = resize_spatial(
                mask,
                (h, w),
                Record(
                    "resize to the first",
                    {"method": "bilinear", "fit": "stretch", "antialias": False},
                ),
                mask=True,
            )
            result["noise_mask"] = upscale(
                mask.reshape(-1, 1, h, w), int(width), int(height), "bilinear", crop
            ).reshape(*mask.shape[:-2], int(height), int(width))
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
            # Select the clipped range before applying its step, as VHS does.
            indexes.extend(range(size)[start:end][::step])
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
                                _integer("count", 1, 0, 16384),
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
                            "skip_missing",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=False,
                            label="skip missing",
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
            ),
            declared_facts=latent_kind_facts("samples"),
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
                    tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.value_equals(
                                    "err_if_missing", not skip_missing
                                ),
                                *(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected(flag)
                                    )
                                    for flag in ("err_if_missing", "err_if_empty")
                                ),
                            ),
                            slot_variants={"pick": "indexes"},
                            inputs={
                                "samples": MappingSource.copy("latent"),
                                "pick.indexes": MappingSource.copy("indexes"),
                                "skip_missing": MappingSource.constant(skip_missing),
                            },
                            outputs={"LATENT": "LATENT"},
                            discard_inputs=("err_if_missing", "err_if_empty"),
                        )
                        for skip_missing in (False, True)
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
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        samples: Any,
        pick: Record,
        skip_missing: bool = False,
    ) -> Mapping[str, object]:
        latent = materialize_latent(samples)
        source = latent["samples"]
        if isinstance(source, MultiStreamLatent):
            streams = cast(MultiStreamLatent[Any], source)
            metadata = latent.get("stream_metadata", {})
            masks = latent.get("noise_mask")
            size = streams.streams[0].payload.shape[0]
            selected: dict[str, Any] = {}
            for stream in streams.streams:
                if stream.payload.shape[0] != size:
                    raise ValueError(
                        "Latent streams must have matching clip counts to select them."
                    )
                description = metadata.get(stream.role, {}).get("description", {})
                if (
                    description.get("kind") == "video"
                    and description.get("temporal", {}).get("axis") == 0
                ):
                    raise ValueError("This latent stores time in its batch axis, not whole clips.")
                part = {**metadata.get(stream.role, {}), "samples": stream.payload}
                if masks is not None:
                    part["noise_mask"] = masks.by_role(stream.role)
                if "batch_index" in latent:
                    part["batch_index"] = latent["batch_index"]
                selected[stream.role] = cls.execute(
                    samples=part, pick=pick, skip_missing=skip_missing
                )["LATENT"]
            result = latent.copy()
            result["samples"] = MultiStreamLatent[Any].from_pairs(
                (role, selected[role]["samples"]) for role in streams.roles
            )
            if masks is not None:
                result["noise_mask"] = MultiStreamLatent[Any].from_pairs(
                    (role, selected[role]["noise_mask"]) for role in masks.roles
                )
            result["batch_index"] = selected[streams.roles[0]]["batch_index"]
            return cls.outputs(LATENT=result)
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
                    str(values["indexes"]), size=size, skip_missing=skip_missing
                )
            except (ValueError, IndexError) as exc:
                raise ValueError(f'Could not select "{values["indexes"]}": {exc}.') from exc
        if pick.key != "indexes" and any(index < 0 or index >= size for index in indices):
            raise ValueError(f"Pick at least one index between {-size} and {size - 1}.")
        result = latent.copy()
        result["samples"] = source[indices].clone()
        if "noise_mask" in latent:
            mask = match_batch_counts([latent["noise_mask"]], count=size)[0]
            result["noise_mask"] = mask[indices].clone()
        batch = latent.get("batch_index", list(range(size)))
        result["batch_index"] = [batch[index] for index in indices]
        select_temporal_description(latent, result, 0, indices)
        return cls.outputs(LATENT=result)


class SplitLatentBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.latent.split_latent_batch"
        return NodeSchema(
            node_type=target,
            display_name="Split Latent Batch",
            category="model/latent/batch",
            body=(
                Input("batch", _LATENT),
                Output("first", _LATENT, declared_facts=latent_kind_facts("batch")),
                _integer("split_at", 1, -(2**53 - 1), 2**53 - 1),
                Output("second", _LATENT, own_row=True, declared_facts=latent_kind_facts("batch")),
            ),
            replacements=(
                ReplacementRule(
                    "VHS_SplitLatents",
                    tuple(
                        ReplacementCase.build(
                            target,
                            when=ReplacementPredicate.all_of(
                                *((when,) if when is not None else ()),
                                *(
                                    ReplacementPredicate.output_connected(count)
                                    for _, count in counts
                                ),
                            )
                            if when is not None or counts
                            else None,
                            nodes={
                                side: ReplacementNode("dinkster.latent.get_latent_size")
                                for side, _ in counts
                            },
                            inputs={
                                "batch": MappingSource.copy("latents"),
                                "split_at": position,
                            },
                            links=tuple(
                                ReplacementLink(side, f"{side}:latent") for side, _ in counts
                            ),
                            outputs={
                                "first": "LATENT_A",
                                "second": "LATENT_B",
                                **{f"{side}:batch_size": count for side, count in counts},
                            },
                        )
                        for counts in (
                            (("first", "A_count"), ("second", "B_count")),
                            (("first", "A_count"),),
                            (("second", "B_count"),),
                            (),
                        )
                        for when, position in (
                            (
                                ReplacementPredicate.any_of(
                                    ReplacementPredicate.input_connected("split_index"),
                                    ReplacementPredicate.value_present("split_index"),
                                ),
                                MappingSource.copy("split_index"),
                            ),
                            (None, MappingSource.constant(0)),
                        )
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
    def execute(cls, *, batch: Any, split_at: int = 1) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        latent = materialize_latent(batch)
        size = len(latent["samples"])
        first, second = latent.copy(), latent.copy()
        for key, value in latent.items():
            if type(value) is torch.Tensor and len(value) == size:
                first[key], second[key] = value[:split_at], value[split_at:]
        return cls.outputs(first=first, second=second)


class RepeatLatentBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            _schema(
                "dinkster.latent.repeat_latent_batch",
                "Repeat Latent Batch",
                (_SAMPLES, _integer("amount", 1, 1, 64)),
                "model/latent/batch",
                declared_facts=latent_kind_facts("samples"),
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
        if isinstance(source, MultiStreamLatent):
            streams = cast(MultiStreamLatent[Any], source)
            masks = samples.get("noise_mask")
            metadata = samples.get("stream_metadata", {})
            repeated: dict[str, Any] = {}
            for stream in streams.streams:
                latent = {**metadata.get(stream.role, {}), "samples": stream.payload}
                if masks is not None:
                    latent["noise_mask"] = masks.by_role(stream.role)
                repeated[stream.role] = cls.execute(samples=latent, amount=amount)["LATENT"]
            result["samples"] = MultiStreamLatent[Any].from_pairs(
                (role, repeated[role]["samples"]) for role in streams.roles
            )
            if masks is not None:
                result["noise_mask"] = MultiStreamLatent[Any].from_pairs(
                    (role, repeated[role]["noise_mask"]) for role in masks.roles
                )
            if "stream_metadata" in samples:
                result["stream_metadata"] = {
                    **metadata,
                    **{
                        role: {**metadata.get(role, {}), **latent_metadata(latent)}
                        for role, latent in repeated.items()
                    },
                }
        else:
            result["samples"] = source.repeat((amount,) + (1,) * (source.ndim - 1))
            if "noise_mask" in samples and samples["noise_mask"].shape[0] > 1:
                mask = samples["noise_mask"]
                result["noise_mask"] = mask.repeat((amount,) + (1,) * (mask.ndim - 1))
            select_temporal_description(
                samples,
                result,
                0,
                (index for _ in range(amount) for index in range(source.shape[0])),
            )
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
            declared_facts=latent_kind_facts("samples"),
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
            value = result[key]
            streams: MultiStreamLatent[Any] | None = None
            if isinstance(value, MultiStreamLatent):
                streams = cast(MultiStreamLatent[Any], value)
                if "video" not in streams.roles:
                    continue
                tensor = streams.by_role("video")
            else:
                tensor = value
            if flip != "none":
                tensor = torch.flip(tensor, dims=[-1 if flip == "horizontal" else -2])
            tensor = torch.rot90(tensor, k=-turns, dims=(-2, -1))
            result[key] = streams.replace("video", tensor) if streams is not None else tensor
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
                declared_facts=latent_kind_facts("samples"),
            ),
            "SetLatentNoiseMask",
        )

    @classmethod
    def execute(
        cls, *, samples: dict[str, Any], mask: Any, if_counts_differ: str = "repeat the last"
    ) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        if isinstance(samples["samples"], MultiStreamLatent):
            return cls.outputs(
                LATENT=_edit_video_stream(
                    samples, cls.execute, mask=mask, if_counts_differ=if_counts_differ
                )
            )
        mask = materialize_image(mask)
        result = samples.copy()
        description = samples.get("description", {})
        temporal = description.get("temporal", {})
        if description.get("kind") == "video" and temporal.get("axis") in (0, 2):
            _, frames = latent_scale(samples)
            mask = match_batch_counts([mask], if_counts_differ, count=frames)[0]
            axis = temporal["axis"]
            utils = importlib.import_module("dinkster_inference.utils")
            mask = utils.reshape_mask(
                mask, (1, 1, samples["samples"].shape[axis], *mask.shape[-2:])
            )
            result["noise_mask"] = mask[0].movedim(0, 1) if axis == 0 else mask
            return cls.outputs(LATENT=result)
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
                declared_facts=latent_kind_facts("samples"),
            ),
            "LatentCrop",
        )

    @classmethod
    def execute(
        cls, *, samples: Any, width: int, height: int, x: int, y: int, vae: Any = None
    ) -> Mapping[str, object]:
        latent = materialize_latent(samples)
        if isinstance(latent["samples"], MultiStreamLatent):
            return cls.outputs(
                LATENT=_edit_video_stream(
                    latent, cls.execute, width=width, height=height, x=x, y=y, vae=vae
                )
            )
        spatial, _ = latent_scale(latent, vae, pixels=True)
        assert spatial is not None
        source = latent["samples"]
        x, y = min(x // spatial, source.shape[-1] - 1), min(y // spatial, source.shape[-2] - 1)
        result = latent.copy()
        result["downscale_ratio_spacial"] = spatial
        rows = slice(y, y + max(1, height // spatial))
        columns = slice(x, x + max(1, width // spatial))
        result["samples"] = source[..., rows, columns]
        mask = latent.get("noise_mask")
        if latent.get("description", {}).get("kind") == "video" and mask is not None:
            mask = resize_spatial(
                mask,
                (
                    source.shape[-2] if mask.shape[-2] != 1 else 1,
                    source.shape[-1] if mask.shape[-1] != 1 else 1,
                ),
                Record(
                    "resize to the first",
                    {"method": "bilinear", "fit": "stretch", "antialias": False},
                ),
                mask=True,
            )
            result["noise_mask"] = mask[
                ...,
                rows if mask.shape[-2] != 1 else slice(None),
                columns if mask.shape[-1] != 1 else slice(None),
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
                        rows=(_integer("feather", 0, 0, 16384),),
                    ),
                    Section(
                        "source_size",
                        label="Source size",
                        collapsed=True,
                        rows=(
                            _combo("fit", ("original size", "stretch", "fill")),
                            batch_count_input(fixed_count=True),
                        ),
                    ),
                ),
                declared_facts=latent_kind_facts("samples_to"),
            ),
            "LatentComposite",
        )
        schema = replacement(
            schema,
            "LatentCompositeMasked",
            {
                "samples_to": MappingSource.copy("destination"),
                "samples_from": MappingSource.copy("source"),
                "mask": MappingSource.copy("mask"),
                "x": MappingSource.copy("x"),
                "y": MappingSource.copy("y"),
            },
        )
        base = schema.replacements[-1].cases[0]
        native = ReplacementCase.build(
            schema.node_type,
            inputs={
                name: MappingSource.copy(name)
                for name in (
                    "samples_to",
                    "samples_from",
                    "vae",
                    "x",
                    "y",
                    "mask",
                    "feather",
                    "if_counts_differ",
                )
            },
            outputs={"LATENT": "LATENT"},
        )
        return replace(
            schema,
            version=2,
            replacements=(
                schema.replacements[0],
                *(
                    ReplacementRule(
                        source,
                        migration=ReplacementMigration(("resize_source",)),
                        cases=tuple(
                            replace(
                                case,
                                when=ReplacementPredicate.all_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected("resize_source")
                                    ),
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_controlled("resize_source")
                                    ),
                                    ReplacementPredicate.value_equals("resize_source", True)
                                    if enabled
                                    else ReplacementPredicate.always(),
                                ),
                                inputs=(
                                    *case.inputs,
                                    (
                                        "fit",
                                        MappingSource.constant(
                                            resized_fit if enabled else "original size"
                                        ),
                                    ),
                                ),
                                discard_inputs=("resize_source",),
                            )
                            for enabled in (True, False)
                        ),
                    )
                    for source, case, resized_fit in (
                        ("LatentCompositeMasked", base, "stretch"),
                        (schema.node_type, native, "fill"),
                    )
                ),
            ),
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
        fit: str = "original size",
        vae: Any = None,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        destination, source = materialize_latent(samples_to), materialize_latent(samples_from)
        if isinstance(source["samples"], MultiStreamLatent):
            streams = cast(MultiStreamLatent[Any], source["samples"])
            if "video" not in streams.roles:
                raise ValueError("Latent Composite needs a video stream in its source.")
            source = {
                **source.get("stream_metadata", {}).get("video", {}),
                "samples": streams.by_role("video"),
            }
        if isinstance(destination["samples"], MultiStreamLatent):

            def composite_video(*, samples: dict[str, Any]) -> Mapping[str, object]:
                return cls.execute(
                    samples_to=samples,
                    samples_from=source,
                    x=x,
                    y=y,
                    mask=mask,
                    feather=feather,
                    fit=fit,
                    vae=vae,
                    if_counts_differ=if_counts_differ,
                )

            return cls.outputs(LATENT=_edit_video_stream(destination, composite_video))
        spatial, _ = latent_scale(destination, vae, pixels=True)
        assert spatial is not None
        target, tensor = destination["samples"], source["samples"]
        if target.shape[1:-2] != tensor.shape[1:-2]:
            raise ValueError("Latent channels and frame counts must match to composite them.")
        if fit in ("stretch", "fill"):
            tensor = resize_spatial(
                tensor,
                target.shape[-2:],
                Record(
                    "resize to the first",
                    {
                        "method": "bilinear",
                        "fit": "fill and crop" if fit == "fill" else "stretch",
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
