"""Native autoregressive video sampler construction."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    MODEL_TYPE,
    SAMPLER_TYPE,
    VAE_TYPE,
    Formula,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.video_latent import empty_video_latent, video_length_note


class SamplerARVideo(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.sampler_ar_video",
            display_name="Sampler AR Video",
            category="model/sampling/samplers",
            body=(
                Input(
                    "num_frame_per_block",
                    TypeExpr.concrete(CORE_INT),
                    default=1,
                    widget=NumberWidget(min=1, max=64),
                    tooltip=(
                        "Frames per autoregressive block. 1 = framewise, "
                        "3 = chunkwise. Must match the checkpoint's training mode."
                    ),
                ),
                Output("SAMPLER", TypeExpr.concrete(SAMPLER_TYPE)),
            ),
        )
        return with_identity_replacement(schema, "SamplerARVideo")

    @classmethod
    def execute(cls, *, num_frame_per_block: int) -> Mapping[str, object]:
        initialize_inference_process()
        samplers = importlib.import_module("dinkster_inference.samplers")
        return cls.outputs(
            SAMPLER=samplers.ksampler("ar_video", {"num_frame_per_block": num_frame_per_block})
        )


class ARVideoI2V(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        schema = NodeSchema(
            node_type="dinkster.misc.models.ar_video_i2_v",
            category="model/conditioning/autoregressive",
            body=(
                Input("model", TypeExpr.concrete(MODEL_TYPE)),
                Input("vae", TypeExpr.concrete(VAE_TYPE)),
                Input("start_image", TypeExpr.concrete(IMAGE_TYPE)),
                Input(
                    "width", integer, default=832, widget=NumberWidget(min=16, max=8192, step=16)
                ),
                Input(
                    "height", integer, default=480, widget=NumberWidget(min=16, max=8192, step=16)
                ),
                Input(
                    "length",
                    integer,
                    default=81,
                    widget=NumberWidget(min=1, max=1024, step=4),
                    value_note=video_length_note(4),
                ),
                Input("batch_size", integer, default=1, widget=NumberWidget(min=1, max=64)),
                Output("MODEL", TypeExpr.concrete(MODEL_TYPE)),
                Output(
                    "LATENT",
                    TypeExpr.concrete(LATENT_TYPE),
                    declared_facts={"latent_kind": Formula('"video"')},
                ),
            ),
        )
        return with_identity_replacement(schema, "ARVideoI2V")

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        vae: Any,
        start_image: object,
        width: int,
        height: int,
        length: int,
        batch_size: int,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        utils = importlib.import_module("dinkster_inference.utils")
        image = utils.common_upscale(
            materialize_image(start_image)[:1].movedim(-1, 1),
            width,
            height,
            "bilinear",
            "center",
        ).movedim(1, -1)
        initial_latent = vae.encode(image[:, :, :, :3])
        patched = model.clone()
        options = patched.model_options.setdefault("transformer_options", {})
        options.setdefault("ar_config", {})["initial_latent"] = initial_latent
        return cls.outputs(
            MODEL=patched,
            LATENT=empty_video_latent(batch_size, 16, length, 4, height, width, 8),
        )
