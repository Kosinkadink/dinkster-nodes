"""Shared conversion between public multi-stream latents and sampler runtime values."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import LatentStream, MultiStreamLatent

from .latent_description import validate_latent_operation


def validate_sampling_latent(latent: Mapping[str, Any], model: Any) -> None:
    for operation in model.model_options.get("sampler_pre_cfg_function", ()):
        validate_latent_operation(latent, operation)


def sampling_model_options(options: Mapping[str, Any], samples: object) -> dict[str, Any]:
    return {
        **options,
        "latent_stream_roles": samples.roles if isinstance(samples, MultiStreamLatent) else (),
    }


def sampled_scale(latent: dict[str, Any], model: Any) -> None:
    """Empty-latent preparation may have changed the model's spatial scale."""
    latent_format = model.get_model_object("latent_format")
    latent["downscale_ratio_spacial"] = latent_format.spacial_downscale_ratio
    latent["downscale_ratio_temporal"] = latent_format.temporal_downscale_ratio


def to_runtime(value: object) -> object:
    if type(value) is not MultiStreamLatent:
        return value
    streams = cast("MultiStreamLatent[object]", value)
    nested_tensor = importlib.import_module("dinkster_inference.nested_tensor")
    return nested_tensor.NestedTensor(stream.payload for stream in streams.streams)


def to_public(value: object, template: object) -> object:
    if type(template) is not MultiStreamLatent:
        return value
    streams = cast("MultiStreamLatent[object]", template)
    payloads = cast(Any, value).unbind()
    return MultiStreamLatent(
        tuple(
            LatentStream(stream.role, payload)
            for stream, payload in zip(streams.streams, payloads, strict=True)
        )
    )
