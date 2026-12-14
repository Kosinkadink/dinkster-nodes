"""Video latent transform nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_INT,
    LATENT_TYPE,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.latent_description import latent_kind_facts, select_temporal_description

_LATENT = TypeExpr.concrete(LATENT_TYPE)


class TrimVideoLatent(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.trim_video_latent",
                display_name="Trim Video Latent",
                category="model/latent",
                body=(
                    Input("samples", _LATENT),
                    Input(
                        "trim_amount",
                        TypeExpr.concrete(CORE_INT),
                        default=0,
                        widget=NumberWidget(min=0, max=99999),
                    ),
                    Output("LATENT", _LATENT, declared_facts=latent_kind_facts("samples")),
                ),
            ),
            "TrimVideoLatent",
        )

    @classmethod
    def execute(cls, *, samples: dict[str, Any], trim_amount: int) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        result = samples.copy()
        source = samples["samples"]
        description = samples.get("description", {})
        temporal = description.get("temporal")
        if description.get("kind") == "video" and temporal is not None:
            axis = temporal["axis"]
            selection = (slice(None),) * axis + (slice(trim_amount, None),)
            result["samples"] = source[selection]
            count = source.shape[axis]
            select_temporal_description(samples, result, axis, slice(trim_amount, None))
            mask = samples.get("noise_mask")
            if (
                mask is not None
                and (axis == 0 or mask.ndim == source.ndim)
                and mask.shape[axis] != 1
                and mask.shape[axis] == count
            ):
                result["noise_mask"] = mask[selection]
            if axis == 0 and "batch_index" in samples:
                result["batch_index"] = samples["batch_index"][trim_amount:]
        else:
            result["samples"] = source[:, :, trim_amount:]
        return cls.outputs(LATENT=result)


class NormalizeVideoLatentStart(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.normalize_video_latent_start",
                display_name="NormalizeVideoLatentStart",
                category="model/conditioning",
                body=(
                    Input("latent", _LATENT),
                    Input(
                        "start_frame_count",
                        TypeExpr.concrete(CORE_INT),
                        default=4,
                        widget=NumberWidget(min=1, max=16384, step=1),
                    ),
                    Input(
                        "reference_frame_count",
                        TypeExpr.concrete(CORE_INT),
                        default=5,
                        widget=NumberWidget(min=1, max=16384, step=1),
                    ),
                    Output("latent", _LATENT, declared_facts=latent_kind_facts("latent")),
                ),
            ),
            "NormalizeVideoLatentStart",
        )

    @classmethod
    def execute(
        cls, *, latent: dict[str, Any], start_frame_count: int, reference_frame_count: int
    ) -> Mapping[str, object]:
        latent = materialize_latent(latent)
        samples = latent["samples"]
        streams: MultiStreamLatent[Any] | None = None
        description = latent.get("description", {})
        if isinstance(samples, MultiStreamLatent):
            streams = cast(MultiStreamLatent[Any], samples)
            if "video" not in streams.roles:
                return cls.outputs(latent=latent)
            samples = streams.by_role("video")
            description = latent.get("stream_metadata", {}).get("video", {}).get("description", {})
        axis = 2
        reduction: tuple[int, ...] = (1, 3, 4)
        temporal = description.get("temporal")
        if description.get("kind") == "video" and temporal is not None:
            axis = temporal["axis"]
            reduction = tuple(
                dim for dim in range(samples.ndim) if dim != axis and (axis == 0 or dim != 0)
            )
        if samples.shape[axis] <= 1:
            return cls.outputs(latent=latent)

        torch = importlib.import_module("torch")
        result = latent.copy()
        normalized_samples = samples.clone()
        selection = (slice(None),) * axis + (slice(None, start_frame_count),)
        source = normalized_samples[selection]
        reference_selection = (slice(None),) * axis + (
            slice(
                start_frame_count,
                start_frame_count + min(reference_frame_count, samples.shape[axis] - 1),
            ),
        )
        reference = normalized_samples[reference_selection]
        source_mean = source.mean(dim=reduction, keepdim=True)
        source_std = source.std(dim=reduction, keepdim=True)
        reference_mean = torch.clamp(reference.mean(), source_mean - 0.3, source_mean + 0.35)
        reference_std = torch.clamp(reference.std(), source_std - 0.35, source_std + 0.5)
        normalized_samples[selection] = (source - source_mean) / (
            source_std + 1e-8
        ) * reference_std + reference_mean
        result["samples"] = (
            streams.replace("video", normalized_samples)
            if streams is not None
            else normalized_samples
        )
        return cls.outputs(latent=result)
