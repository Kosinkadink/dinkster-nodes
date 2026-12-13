"""RelayVSR keyframe conditioning and Flash decoder inputs."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CORE_FLOAT,
    IMAGE_TYPE,
    LATENT_TYPE,
    MODEL_TYPE,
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
    materialize_latent,
    with_identity_replacement,
)


class RelayVSRConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.wan.relay_vsr_conditioning",
                display_name="RelayVSR conditioning",
                category="model/conditioning/wan",
                description=(
                    "Conditioning and empty latent for RelayVSR video upscaling. "
                    "Sample with one step at CFG 1; "
                    "VSR decode restores the frames between keyframes."
                ),
                body=(
                    Input("model", TypeExpr.concrete(MODEL_TYPE)),
                    Input(
                        "images",
                        TypeExpr.concrete(IMAGE_TYPE),
                        tooltip="Source video at native resolution; the model sets the scale.",
                    ),
                    Output("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
                    Output(
                        "latent",
                        TypeExpr.concrete(LATENT_TYPE),
                        declared_facts={"latent_kind": Formula('"video"')},
                    ),
                ),
            ),
            "RelayVSRConditioning",
        )

    @classmethod
    def execute(cls, *, model: Any, images: object) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        vsr = importlib.import_module("dinkster_inference.ldm.wan.model_vsr")
        pixels = materialize_image(images)
        diffusion_model = model.model.diffusion_model
        keyframes = vsr.relay_keyframes(pixels.shape[0])
        positive = [
            [
                diffusion_model.positive_conditioning.unsqueeze(0).clone(),
                {"lq_images": pixels[keyframes]},
            ]
        ]
        size = vsr.relay_latent_size(
            pixels.shape[1], pixels.shape[2], diffusion_model.latent_stride
        )
        latent = torch.zeros(
            (1, model.model.latent_format.latent_channels, len(keyframes), *size),
            device=management.intermediate_device(),
        )
        return cls.outputs(
            positive=positive,
            latent={
                "samples": latent,
                "description": {
                    "kind": "video",
                    "temporal": {
                        "axis": 2,
                        "sizes": [1]
                        + [
                            end - start
                            for start, end in zip(keyframes, keyframes[1:], strict=False)
                        ],
                    },
                },
            },
        )


class VSRDecode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.wan.vsr_decode",
                display_name="VSR decode",
                category="latent",
                description="Decode RelayVSR latents using the same low-quality source frames.",
                body=(
                    Input("vae", TypeExpr.concrete(VAE_TYPE)),
                    Input("samples", TypeExpr.concrete(LATENT_TYPE)),
                    Input("images", TypeExpr.concrete(IMAGE_TYPE)),
                    Input(
                        "detail",
                        TypeExpr.concrete(CORE_FLOAT),
                        default=1.0,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                        tooltip="Detail added to the bicubic upscale; 1 keeps full model output.",
                    ),
                    Output("IMAGE", TypeExpr.concrete(IMAGE_TYPE)),
                ),
            ),
            "VSRDecode",
        )

    @classmethod
    def execute(
        cls, *, vae: Any, samples: object, images: object, detail: float = 1.0
    ) -> Mapping[str, object]:
        decoded = vae.decode(
            materialize_latent(samples)["samples"],
            vae_options={"lq_images": materialize_image(images), "detail": detail},
        )
        return cls.outputs(IMAGE=decoded.reshape(-1, *decoded.shape[-3:]))
