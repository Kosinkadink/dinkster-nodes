"""Native ComfyUI resize, batching, and color-transfer nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_INT,
    CORE_STRING,
    LATENT_TYPE,
    ComboOption,
    ComboWidget,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    MultiStreamLatent,
    Node,
    NodeSchema,
    Numbered,
    Output,
    Record,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    StringWidget,
    TypeExpr,
    ValueTransform,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    batch_size_rule,
    batch_target_size,
    resize_spatial,
)

_LATENT = TypeExpr.concrete(LATENT_TYPE)


def _sample_parts(value: Any) -> list[Any]:
    if isinstance(value, MultiStreamLatent):
        return [stream.payload for stream in cast(MultiStreamLatent[Any], value).streams]
    return [value]


def _join_samples(values: list[Any], if_sizes_differ: Record | None, join_time: bool) -> Any:
    torch = importlib.import_module("torch")
    first = values[0]
    if isinstance(first, MultiStreamLatent):
        if not all(first.same_topology(value) for value in values):
            raise ValueError("Cannot batch latents with different parts.")
        return MultiStreamLatent[Any].from_pairs(
            (
                role,
                _join_samples(
                    [value.by_role(role) for value in values], if_sizes_differ, join_time
                ),
            )
            for role in first.roles
        )
    values = [torch.as_tensor(value) for value in values]
    first = values[0]
    tensors: list[Any] = []
    dim = 2 if join_time else 0
    for samples in values:
        if samples.shape[1] != first.shape[1]:
            raise ValueError(
                f"Cannot batch latents with {first.shape[1]} and {samples.shape[1]} channels."
            )
        if samples.ndim != first.ndim or (
            not join_time and samples.shape[2:-2] != first.shape[2:-2]
        ):
            raise ValueError("Cannot batch latents with different frame counts or dimensions.")
        if join_time and samples.shape[0] != first.shape[0]:
            raise ValueError("Cannot join video latents with different batch sizes end to end.")
    # Audio parts joined along time have at most one spatial axis.
    resize_height = not join_time or first.ndim >= 5
    resize_width = not join_time or first.ndim >= 4
    height, width = batch_target_size(
        [
            (samples.shape[-2] if resize_height else 1, samples.shape[-1] if resize_width else 1)
            for samples in values
        ],
        if_sizes_differ,
        "latents",
    )
    for samples in values:
        spatial_axes = slice(3, None) if join_time else slice(-2, None)
        target = (height, width) if resize_height else (width,) if resize_width else ()
        if samples.shape[spatial_axes] != target:
            samples = resize_spatial(
                samples,
                (height if resize_height else samples.shape[-2], width),
                if_sizes_differ,
            )
        tensors.append(samples.to(first))
    return torch.cat(tensors, dim=dim)


def _fitting_mask(mask: Any, samples: Any) -> Any:
    if mask is None:
        return None
    if isinstance(samples, MultiStreamLatent):
        if not samples.same_topology(mask):
            return None
        pairs = [
            (role, _fitting_mask(mask.by_role(role), samples.by_role(role)))
            for role in samples.roles
        ]
        if any(value is None for _, value in pairs):
            return None
        return MultiStreamLatent[Any].from_pairs(pairs)
    torch = importlib.import_module("torch")
    samples = torch.as_tensor(samples)
    mask = torch.as_tensor(mask).to(samples)
    if mask.ndim == 3 and samples.ndim >= 4:
        mask = mask.unsqueeze(1)
    if mask.ndim == samples.ndim - 1:
        mask = mask.unsqueeze(1)
    shape = (samples.shape[0], 1, *samples.shape[2:])
    if mask.ndim != len(shape) or any(
        actual not in (1, expected) for actual, expected in zip(mask.shape, shape, strict=True)
    ):
        return None
    return mask.expand(shape)


def _batch_latents(
    latents: list[dict[str, Any]],
    if_sizes_differ: Record | None = None,
    video_latents: str = "keep_separate",
) -> dict[str, Any]:
    if not latents:
        raise ValueError("There are no latents to join.")
    latents = [materialize_latent(latent) for latent in latents]
    values = [latent["samples"] for latent in latents]
    is_video = [any(len(part.shape) == 5 for part in _sample_parts(value)) for value in values]
    join_time = video_latents == "join_end_to_end" and any(is_video)
    if join_time and not all(is_video):
        raise ValueError("Picture latents and video latents cannot be joined end to end.")
    result = latents[0].copy()
    result.pop("noise_mask", None)
    result["samples"] = _join_samples(values, if_sizes_differ, join_time)
    indices: list[int] = []
    for latent, value in zip(latents, values, strict=True):
        indices.extend(latent.get("batch_index", list(range(_sample_parts(value)[0].shape[0]))))
        if join_time:
            break
    result["batch_index"] = indices
    masks = [
        _fitting_mask(latent.get("noise_mask"), value)
        for latent, value in zip(latents, values, strict=True)
    ]
    if all(mask is not None for mask in masks):
        result["noise_mask"] = _join_samples(masks, if_sizes_differ, join_time)
    return result


class BatchLatentsNode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.batch_latents",
                display_name="Batch Latents",
                category="model/latent/batch",
                body=(
                    Output("LATENT", _LATENT, own_row=True),
                    Input(
                        "video_latents",
                        TypeExpr.concrete(CORE_COMBO),
                        default="keep_separate",
                        label="video latents",
                        widget=ComboWidget(
                            (
                                ComboOption("keep_separate", label="keep separate"),
                                ComboOption("join_end_to_end", label="join end to end"),
                            )
                        ),
                    ),
                    Group(
                        "latents",
                        value=Input("latent", _LATENT, accepts_list=True),
                        min_members=1,
                        max_members=50,
                        optional_after_minimum=True,
                        keys=Numbered("latent", start=0),
                    ),
                    batch_resize_section(latent=True),
                ),
                validate=(batch_size_rule("latents", latent=True),),
            ),
            "BatchLatentsNode",
        )
        rule = schema.replacements[0]
        case = replace(
            rule.cases[-1],
            inputs=(
                ("video_latents", MappingSource.copy("video_latents")),
                ("if_sizes_differ.method", MappingSource.constant("bilinear")),
                ("if_sizes_differ.antialias", MappingSource.constant(False)),
                ("if_sizes_differ.fit", MappingSource.constant("fill and crop")),
            ),
            slot_variants=(("if_sizes_differ", "resize to the first"),),
        )
        return replace(
            schema,
            replacements=(
                replace(rule, cases=(case,)),
                ReplacementRule(
                    from_type="LatentBatch",
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"if_sizes_differ": "resize to the first"},
                            input_families={
                                "latents": InputFamilyMapping.from_members(
                                    InputFamilyMember.build(
                                        "latent0", inputs={"latent": MappingSource.copy("samples1")}
                                    ),
                                    InputFamilyMember.build(
                                        "latent1", inputs={"latent": MappingSource.copy("samples2")}
                                    ),
                                ),
                            },
                            inputs={
                                "if_sizes_differ.method": MappingSource.constant("bilinear"),
                                "if_sizes_differ.antialias": MappingSource.constant(False),
                                "if_sizes_differ.fit": MappingSource.constant("fill and crop"),
                            },
                            outputs={"LATENT": "LATENT"},
                        ),
                    ),
                ),
                ReplacementRule(
                    "VHS_MergeLatents",
                    tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                *(
                                    (ReplacementPredicate.value_equals("merge_strategy", strategy),)
                                    if strategy
                                    else ()
                                ),
                                *(
                                    (ReplacementPredicate.value_equals("scale_method", "bislerp"),)
                                    if bislerp
                                    else ()
                                ),
                            )
                            if strategy or bislerp
                            else None,
                            slot_variants={"if_sizes_differ": size_policy},
                            inputs={
                                "if_sizes_differ.antialias": MappingSource.constant(False),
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
                                "latents": InputFamilyMapping.from_members(
                                    *(
                                        InputFamilyMember.build(
                                            f"latent{index}",
                                            inputs={"latent": MappingSource.copy(name)},
                                        )
                                        for index, name in enumerate(("latents_A", "latents_B"))
                                    )
                                )
                            },
                            nodes={
                                "info": ReplacementNode.build("dinkster.latent.get_latent_size")
                            },
                            links=(ReplacementLink("LATENT", "info:latent"),),
                            outputs={"LATENT": "LATENT", "info:batch_size": "count"},
                            discard_inputs=("merge_strategy", "scale_method", "crop"),
                            warning="Bislerp scaling becomes bilinear." if bislerp else "",
                        )
                        for strategy, size_policy in (
                            ("match larger", "resize to the largest"),
                            ("match smaller", "resize to the smallest"),
                            ("match B", "resize to the last"),
                            (None, "resize to the first"),
                        )
                        for bislerp in (True, False)
                    ),
                    migration=ReplacementMigration(
                        ("latents_A", "latents_B", "merge_strategy", "scale_method", "crop")
                    ),
                    source_body=(
                        Input("latents_A", _LATENT),
                        Input("latents_B", _LATENT),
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
                        Output("LATENT", _LATENT),
                        Output("count", TypeExpr.concrete(CORE_INT)),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        latents: Members[Item],
        if_sizes_differ: Record | None = None,
        video_latents: str = "keep_separate",
    ) -> Mapping[str, object]:
        values: list[dict[str, Any]] = []
        for member in latents:
            value: Any = member.value
            values.extend(cast(list[dict[str, Any]], value) if isinstance(value, list) else [value])
        return cls.outputs(LATENT=_batch_latents(values, if_sizes_differ, video_latents))
