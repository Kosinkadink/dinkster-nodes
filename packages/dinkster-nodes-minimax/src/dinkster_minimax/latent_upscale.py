"""MiniMax H3 video latent upscaling without resampling the audio stream."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_INT,
    LATENT_TYPE,
    LATENT_UPSCALE_MODEL_TYPE,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.latent_description import latent_kind_facts


class MiniMaxH3LatentUpscaleWithModel(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        latent = TypeExpr.concrete(LATENT_TYPE)
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.minimax.mini_max_h3_latent_upscale_with_model",
                display_name="MiniMax H3 latent upscale with model",
                category="model/latent/minimax",
                description="Resizes the video latent with an upscale model; audio is unchanged.",
                body=(
                    Input("model", TypeExpr.concrete(LATENT_UPSCALE_MODEL_TYPE)),
                    Input("samples", latent),
                    Input(
                        "width",
                        TypeExpr.concrete(CORE_INT),
                        default=2560,
                        widget=NumberWidget(min=32, max=16384, step=32),
                    ),
                    Input(
                        "height",
                        TypeExpr.concrete(CORE_INT),
                        default=1440,
                        widget=NumberWidget(min=32, max=16384, step=32),
                    ),
                    Output("LATENT", latent, declared_facts=latent_kind_facts("samples")),
                ),
            ),
            "MiniMaxH3LatentUpscaleWithModel",
        )

    @classmethod
    def execute(
        cls, *, model: Any, samples: object, width: int, height: int
    ) -> Mapping[str, object]:
        source = materialize_latent(samples)
        latents = source["samples"]
        streams = (
            cast("MultiStreamLatent[Any]", latents)
            if isinstance(latents, MultiStreamLatent)
            else None
        )
        video: Any = streams.by_role("video") if streams is not None else cast("Any", latents)
        size = (video.shape[2], height // 16, width // 16)
        if size == tuple(video.shape[2:]):
            return cls.outputs(LATENT=samples)
        initialize_inference_process()
        management = importlib.import_module("dinkster_inference.model_management")
        management.load_models_gpu(
            [model], memory_required=model.model.memory_required(video.shape, size)
        )
        upscaled = model.model(video.to(device=model.load_device, dtype=model.model_dtype()), size)
        upscaled = upscaled.to(device=management.intermediate_device(), dtype=video.dtype)
        out = source.copy()
        out["samples"] = streams.replace("video", upscaled) if streams is not None else upscaled
        out.pop("noise_mask", None)
        return cls.outputs(LATENT=out)
