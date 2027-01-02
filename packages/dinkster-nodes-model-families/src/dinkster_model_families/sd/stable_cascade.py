"""Stable Cascade latent creation, encoding and prior conditioning."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    CORE_INT,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    materialize_image,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import VAE as _VAE

_STAGES = (Output("stage_c", _LATENT), Output("stage_b", _LATENT))

_COMPRESSION = Input(
    "compression",
    TypeExpr.concrete(CORE_INT),
    default=42,
    widget=NumberWidget(min=4, max=128, step=1),
)


class StableCascade_EmptyLatentImage(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.stable_cascade_empty_latent_image",
            display_name="Empty Stable Cascade Latent Image",
            category="model/latent/stable cascade",
            body=(
                Input(
                    "width",
                    TypeExpr.concrete(CORE_INT),
                    default=1024,
                    widget=NumberWidget(min=256, max=16384, step=8),
                ),
                Input(
                    "height",
                    TypeExpr.concrete(CORE_INT),
                    default=1024,
                    widget=NumberWidget(min=256, max=16384, step=8),
                ),
                Input(
                    "batch_size",
                    TypeExpr.concrete(CORE_INT),
                    default=1,
                    widget=NumberWidget(min=1, max=4096),
                ),
                Section("advanced", label="Compression", collapsed=True, rows=(_COMPRESSION,)),
                *_STAGES,
            ),
        )
        return with_identity_replacement(schema, "StableCascade_EmptyLatentImage")

    @classmethod
    def execute(
        cls, *, width: int, height: int, compression: int, batch_size: int = 1
    ) -> Mapping[str, object]:
        torch = importlib.import_module("torch")
        return cls.outputs(
            stage_c={
                "samples": torch.zeros(
                    [batch_size, 16, height // compression, width // compression]
                )
            },
            stage_b={"samples": torch.zeros([batch_size, 4, height // 4, width // 4])},
        )


class StableCascade_StageC_VAEEncode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.stable_cascade_stage_c_vae_encode",
            display_name="Stable Cascade Stage C VAE Encode",
            category="model/latent/stable cascade",
            body=(
                Input("image", _IMAGE),
                Input("vae", _VAE),
                Section("advanced", label="Compression", collapsed=True, rows=(_COMPRESSION,)),
                *_STAGES,
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "StableCascade_StageC_VAEEncode")

    @classmethod
    def execute(cls, *, image: Any, vae: Any, compression: int) -> Mapping[str, object]:
        image = materialize_image(image)
        torch = importlib.import_module("torch")
        utils = importlib.import_module("dinkster_inference.utils")
        width, height = image.shape[-2], image.shape[-3]
        resized = utils.common_upscale(
            image.movedim(-1, 1),
            (width // compression) * vae.downscale_ratio,
            (height // compression) * vae.downscale_ratio,
            "bicubic",
            "center",
        ).movedim(1, -1)
        encoded = vae.encode(resized[:, :, :, :3])
        return cls.outputs(
            stage_c={"samples": encoded},
            stage_b={
                "samples": torch.zeros([encoded.shape[0], 4, (height // 8) * 2, (width // 8) * 2])
            },
        )


class StableCascade_StageB_Conditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.stable_cascade_stage_b_conditioning",
            category="model/conditioning/stable cascade",
            body=(
                Input("conditioning", _CONDITIONING),
                Input("stage_c", _LATENT),
                Output("CONDITIONING", _CONDITIONING),
            ),
            display_name="Stable Cascade Stage B Conditioning",
        )
        return with_identity_replacement(schema, "StableCascade_StageB_Conditioning")

    @classmethod
    def execute(
        cls, *, conditioning: Sequence[Sequence[Any]], stage_c: Mapping[str, Any]
    ) -> Mapping[str, object]:
        stage_c = materialize_latent(stage_c)
        prior = materialize_image(stage_c["samples"])
        return cls.outputs(
            CONDITIONING=[
                [text, {**metadata, "stable_cascade_prior": prior}]
                for text, metadata in conditioning
            ]
        )


class StableCascade_SuperResolutionControlnet(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.sd.stable_cascade_super_resolution_controlnet",
            category="experimental/stable cascade",
            body=(
                Input("image", _IMAGE),
                Input("vae", _VAE),
                Output("controlnet_input", _IMAGE),
                *_STAGES,
            ),
            occupies=("gpu",),
            display_name="Stable Cascade Super Resolution ControlNet",
        )
        return with_identity_replacement(schema, "StableCascade_SuperResolutionControlnet")

    @classmethod
    def execute(cls, *, image: Any, vae: Any) -> Mapping[str, object]:
        image = materialize_image(image)
        torch = importlib.import_module("torch")
        width, height, batch_size = image.shape[-2], image.shape[-3], image.shape[0]
        return cls.outputs(
            controlnet_input=vae.encode(image[:, :, :, :3]).movedim(1, -1),
            stage_c={"samples": torch.zeros([batch_size, 16, height // 16, width // 16])},
            stage_b={"samples": torch.zeros([batch_size, 4, height // 2, width // 2])},
        )
