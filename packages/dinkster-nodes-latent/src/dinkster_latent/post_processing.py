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
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementRule,
    StringWidget,
    TypeExpr,
    materialize_latent,
    with_identity_replacement,
)

_LATENT = TypeExpr.concrete(LATENT_TYPE)


def _sample_parts(value: Any) -> list[Any]:
    if isinstance(value, MultiStreamLatent):
        return [stream.payload for stream in cast(MultiStreamLatent[Any], value).streams]
    return [value]


def _common_upscale(value: Any, width: int, height: int, method: str, crop: str) -> Any:
    return importlib.import_module("dinkster_inference.utils").common_upscale(
        value, width, height, method, crop
    )


def _join_samples(values: list[Any], when_sizes_differ: str, join_time: bool) -> Any:
    torch = importlib.import_module("torch")
    first = values[0]
    if isinstance(first, MultiStreamLatent):
        if not all(first.same_topology(value) for value in values):
            raise ValueError("Cannot batch latents with different parts.")
        return MultiStreamLatent[Any].from_pairs(
            (
                role,
                _join_samples(
                    [value.by_role(role) for value in values], when_sizes_differ, join_time
                ),
            )
            for role in first.roles
        )
    if not hasattr(first, "detach"):
        first = torch.as_tensor(first)
    tensors: list[Any] = []
    dim = 2 if join_time else 0
    for samples in values:
        if not hasattr(samples, "detach"):
            samples = torch.as_tensor(samples)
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
        spatial_axes = slice(3, None) if join_time else slice(-2, None)
        if samples.shape[spatial_axes] != first.shape[spatial_axes]:
            if when_sizes_differ == "stop":
                raise ValueError("Latent sizes differ. Choose resize to the first to batch them.")
            samples = _common_upscale(
                samples,
                first.shape[-1],
                samples.shape[-2] if join_time and first.ndim == 4 else first.shape[-2],
                "bilinear",
                "center",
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
    when_sizes_differ: str = "stop",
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
    result["samples"] = _join_samples(values, when_sizes_differ, join_time)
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
        result["noise_mask"] = _join_samples(masks, when_sizes_differ, join_time)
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
                    Input(
                        "when_sizes_differ",
                        TypeExpr.concrete(CORE_COMBO),
                        default="stop",
                        label="when sizes differ",
                        widget=ComboWidget(
                            (
                                ComboOption("stop"),
                                ComboOption("resize_to_first", label="resize to the first"),
                            )
                        ),
                    ),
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
                    Output("LATENT", _LATENT),
                ),
            ),
            "BatchLatentsNode",
        )
        rule = schema.replacements[0]
        case = replace(
            rule.cases[0],
            inputs=(("when_sizes_differ", MappingSource.constant("resize_to_first")),),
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
                            inputs={"when_sizes_differ": MappingSource.constant("resize_to_first")},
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
                            outputs={"LATENT": "LATENT"},
                        ),
                    ),
                ),
                ReplacementRule(
                    from_type="VHS_MergeLatents",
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
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={"when_sizes_differ": MappingSource.constant("resize_to_first")},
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
                            warning="If the sizes differ, images are fitted to the first one.",
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        latents: Members[Item],
        when_sizes_differ: str = "stop",
        video_latents: str = "keep_separate",
    ) -> Mapping[str, object]:
        values: list[dict[str, Any]] = []
        for member in latents:
            value: Any = member.value
            values.extend(cast(list[dict[str, Any]], value) if isinstance(value, list) else [value])
        return cls.outputs(LATENT=_batch_latents(values, when_sizes_differ, video_latents))
