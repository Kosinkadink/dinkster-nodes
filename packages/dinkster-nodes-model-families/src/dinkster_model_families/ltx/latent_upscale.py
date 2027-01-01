from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    Output,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import LATENT_UPSCALE_MODEL as _LATENT_UPSCALE_MODEL
from dinkster_pack_helpers.declaration_types import VAE as _VAE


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
                Output("LATENT", _LATENT),
            ),
            occupies=("gpu",),
            display_name="LTXV Latent Upsampler",
        )
        return with_identity_replacement(schema, "LTXVLatentUpsampler")

    @classmethod
    def execute(cls, *, samples: object, upscale_model: Any, vae: Any) -> Mapping[str, object]:
        source = materialize_latent(samples)
        latents = source["samples"]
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
        result["samples"] = upsampled.to(dtype=input_dtype, device=management.intermediate_device())
        result.pop("noise_mask", None)
        return cls.outputs(LATENT=result)
