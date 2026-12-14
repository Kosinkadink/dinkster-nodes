from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    LATENT_TYPE,
    LATENT_UPSCALE_MODEL_TYPE,
    VAE_TYPE,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.latent_description import latent_kind_facts

_LATENT = TypeExpr.concrete(LATENT_TYPE)

_LATENT_UPSCALE_MODEL = TypeExpr.concrete(LATENT_UPSCALE_MODEL_TYPE)

_VAE = TypeExpr.concrete(VAE_TYPE)


class LTXVLatentUpsampler(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_latent_upsampler",
            category="model/latent/ltxv",
            body=(
                Input("samples", _LATENT),
                Input("upscale_model", _LATENT_UPSCALE_MODEL),
                Input("vae", _VAE),
                Output("LATENT", _LATENT, declared_facts=latent_kind_facts("samples")),
            ),
        )
        return with_identity_replacement(schema, "LTXVLatentUpsampler")

    @classmethod
    def execute(cls, *, samples: object, upscale_model: Any, vae: Any) -> Mapping[str, object]:
        source = materialize_latent(samples)
        payload = source["samples"]
        streams = (
            cast(MultiStreamLatent[Any], payload)
            if isinstance(payload, MultiStreamLatent)
            else None
        )
        if streams is not None and "video" not in streams.roles:
            raise ValueError("Latent upscaling needs a video stream.")
        latents: Any = streams.by_role("video") if streams is not None else cast(Any, payload)
        input_dtype = latents.dtype
        initialize_inference_process()
        management = importlib.import_module("dinkster_inference.model_management")
        management.load_models_gpu(
            [upscale_model], memory_required=math.prod(latents.shape) * 3000.0
        )
        latents = latents.to(dtype=upscale_model.model_dtype(), device=upscale_model.load_device)
        statistics = vae.first_stage_model.per_channel_statistics
        upsampled = statistics.normalize(upscale_model.model(statistics.un_normalize(latents)))
        result = source.copy()
        upsampled = upsampled.to(dtype=input_dtype, device=management.intermediate_device())
        result["samples"] = (
            streams.replace("video", upsampled) if streams is not None else upsampled
        )
        result.pop("noise_mask", None)
        return cls.outputs(LATENT=result)
