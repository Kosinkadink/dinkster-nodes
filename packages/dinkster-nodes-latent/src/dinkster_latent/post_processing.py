"""Native ComfyUI resize, batching, and color-transfer nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    LATENT_TYPE,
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


def _batch_latents(latents: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not latents:
        return None
    torch = importlib.import_module("torch")
    latents = [materialize_latent(latent) for latent in latents]
    result = latents[0].copy()
    first = latents[0]["samples"]
    tensors: list[Any] = []
    result_batch_indices: list[int] = []
    result["batch_index"] = result_batch_indices
    for latent in latents:
        samples = latent["samples"]
        if not hasattr(samples, "detach"):
            samples = torch.as_tensor(samples)
        if samples.shape[1:] != first.shape[1:]:
            samples = _common_upscale(
                samples, first.shape[-1], first.shape[-2], "bilinear", "center"
            )
        tensors.append(samples)
        batch_indices = cast("list[int]", latent.get("batch_index", list(range(samples.shape[0]))))
        result_batch_indices.extend(batch_indices)
    result["samples"] = torch.cat(tensors, dim=0)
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
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    from_type="LatentBatch",
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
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
    def execute(cls, *, latents: Members[Item]) -> Mapping[str, object]:
        return cls.outputs(
            LATENT=_batch_latents([cast(dict[str, Any], member.value) for member in latents])
        )
