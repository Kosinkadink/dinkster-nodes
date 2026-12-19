"""Z-Image Omni conditioning."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    BooleanWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    Section,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import CLIP_VISION as _CLIP_VISION
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.prompt_widget import EMBEDDING_PROMPT


class TextEncodeZImageOmni(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.text_encode_z_image_omni",
            category="model/conditioning/z-image",
            body=(
                Input("clip", _CLIP),
                Input("image_encoder", _CLIP_VISION, required=False),
                Input("prompt", _STRING, widget=EMBEDDING_PROMPT),
                Input("vae", _VAE, required=False),
                Input("image1", _IMAGE, required=False),
                Input("image2", _IMAGE, required=False),
                Input("image3", _IMAGE, required=False),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "auto_resize_images",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=True,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Output("CONDITIONING", _CONDITIONING),
            ),
            occupies=("gpu",),
            display_name="Text Encode Z-Image Omni",
        )
        return with_identity_replacement(schema, "TextEncodeZImageOmni")

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        prompt: str,
        image_encoder: Any = None,
        auto_resize_images: bool = True,
        vae: Any = None,
        image1: object = None,
        image2: object = None,
        image3: object = None,
    ) -> Mapping[str, object]:
        images = [
            materialize_image(image) for image in (image1, image2, image3) if image is not None
        ]
        fragments: list[str] = []
        template: str | None = None
        if images:
            fragments = ["<|im_start|>user\n<|vision_start|>"]
            fragments.extend("<|vision_end|><|vision_start|>" for _ in range(len(images) - 1))
            fragments.append("<|vision_end|><|im_end|>")
            template = "<|vision_end|>{}<|im_end|>\n<|im_start|>assistant\n<|vision_start|>"
        encoded = (
            [image_encoder.encode_image(image) for image in images]
            if image_encoder is not None
            else []
        )
        references: list[Any] = []
        if vae is not None:
            for image in images:
                if auto_resize_images:
                    initialize_inference_process()
                    samples = image.movedim(-1, 1)
                    scale = math.sqrt(1_048_576 / (samples.shape[3] * samples.shape[2]))
                    width, height = (
                        round(samples.shape[3] * scale / 8) * 8,
                        round(samples.shape[2] * scale / 8) * 8,
                    )
                    image = (
                        importlib.import_module("dinkster_inference.utils")
                        .common_upscale(samples, width, height, "area", "disabled")
                        .movedim(1, -1)
                    )
                references.append(vae.encode(image))
        conditioning: Any = clip.encode_from_tokens_scheduled(
            clip.tokenize(prompt, llama_template=template)
        )
        embeds = [
            clip.encode_from_tokens_scheduled(clip.tokenize(fragment, llama_template="{}"))[0][0]
            for fragment in fragments
        ]
        if references:
            conditioning = cast(
                "Any",
                conditioning_set_values(
                    conditioning, {"reference_latents": references}, append=True
                ),
            )
        if encoded:
            conditioning = cast(
                "Any",
                conditioning_set_values(
                    conditioning, {"clip_vision_outputs": encoded}, append=True
                ),
            )
        if embeds:
            conditioning = cast(
                "Any",
                conditioning_set_values(
                    conditioning, {"reference_latents_text_embeds": embeds}, append=True
                ),
            )
        return cls.outputs(CONDITIONING=conditioning)
