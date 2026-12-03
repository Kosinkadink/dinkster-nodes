"""Native ComfyUI resize, batching, and color-transfer nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_COMBO,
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
    Node,
    NodeSchema,
    Numbered,
    Output,
    ReplacementCase,
    ReplacementRule,
    TypeExpr,
    materialize_latent,
    with_identity_replacement,
)

_LATENT = TypeExpr.concrete(LATENT_TYPE)


def _common_upscale(value: Any, width: int, height: int, method: str, crop: str) -> Any:
    return importlib.import_module("dinkster_inference.utils").common_upscale(
        value, width, height, method, crop
    )


def _batch_latents(
    latents: list[dict[str, Any]], when_sizes_differ: str = "stop"
) -> dict[str, Any] | None:
    if not latents:
        return None
    torch = importlib.import_module("torch")
    latents = [materialize_latent(latent) for latent in latents]
    result = latents[0].copy()
    first = latents[0]["samples"]
    if not hasattr(first, "detach"):
        first = torch.as_tensor(first)
    tensors: list[Any] = []
    masks: list[Any] = []
    has_mask = any("noise_mask" in latent for latent in latents)
    result_batch_indices: list[int] = []
    result["batch_index"] = result_batch_indices
    for latent in latents:
        samples = latent["samples"]
        if not hasattr(samples, "detach"):
            samples = torch.as_tensor(samples)
        if samples.shape[1] != first.shape[1]:
            raise ValueError(
                f"Cannot batch latents with {first.shape[1]} and {samples.shape[1]} channels."
            )
        if samples.ndim != first.ndim or samples.shape[2:-2] != first.shape[2:-2]:
            raise ValueError("Cannot batch latents with different frame counts or dimensions.")
        if samples.shape[-2:] != first.shape[-2:]:
            if when_sizes_differ == "stop":
                raise ValueError("Latent sizes differ. Choose resize to the first to batch them.")
            samples = _common_upscale(
                samples, first.shape[-1], first.shape[-2], "bilinear", "center"
            )
        tensors.append(samples.to(first))
        if has_mask:
            mask = latent.get("noise_mask")
            if mask is None:
                mask = torch.ones(
                    (samples.shape[0], 1, *first.shape[2:]), device=first.device, dtype=first.dtype
                )
            else:
                mask = torch.as_tensor(mask).to(first)
                if mask.ndim == 3:
                    mask = mask.unsqueeze(1)
                if first.ndim == 5 and mask.ndim == 4:
                    mask = mask.unsqueeze(2).expand(-1, -1, first.shape[2], -1, -1)
                mask = _common_upscale(mask, first.shape[-1], first.shape[-2], "bilinear", "center")
                mask = mask[[index % mask.shape[0] for index in range(samples.shape[0])]]
            masks.append(mask)
        batch_indices = cast("list[int]", latent.get("batch_index", list(range(samples.shape[0]))))
        result_batch_indices.extend(batch_indices)
    result["samples"] = torch.cat(tensors, dim=0)
    if has_mask:
        result["noise_mask"] = torch.cat(masks, dim=0)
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
                    Group(
                        "latents",
                        value=Input("latent", _LATENT),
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
            ),
        )

    @classmethod
    def execute(
        cls, *, latents: Members[Item], when_sizes_differ: str = "stop"
    ) -> Mapping[str, object]:
        return cls.outputs(
            LATENT=_batch_latents(
                [cast(dict[str, Any], member.value) for member in latents], when_sizes_differ
            )
        )
