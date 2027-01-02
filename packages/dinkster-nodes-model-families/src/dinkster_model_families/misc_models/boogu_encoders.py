"""Boogu Image edit conditioning."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    Group,
    Input,
    Item,
    Members,
    Named,
    Node,
    NodeSchema,
    Output,
    Section,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import STRING as _STRING
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.prompt_widget import EMBEDDING_PROMPT


class TextEncodeBooguEdit(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.text_encode_boogu_edit",
            category="model/conditioning/boogu",
            body=(
                Input("clip", _CLIP),
                Input("prompt", _STRING, widget=EMBEDDING_PROMPT),
                Input("vae", _VAE),
                Group(
                    "images",
                    value=Input("image", _IMAGE, required=False),
                    min_members=0,
                    keys=Named(tuple(f"image_{index}" for index in range(1, 17))),
                ),
                Section(
                    "advanced",
                    label="Negative Prompt",
                    collapsed=True,
                    rows=(
                        Input(
                            "negative_prompt",
                            _STRING,
                            widget=EMBEDDING_PROMPT,
                        ),
                    ),
                ),
                Output("positive", _CONDITIONING),
                Output("negative", _CONDITIONING),
            ),
            occupies=("gpu",),
            display_name="Text Encode Boogu Edit",
        )
        return with_identity_replacement(schema, "TextEncodeBooguEdit")

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        prompt: str,
        negative_prompt: str,
        vae: Any = None,
        images: Members[Item] = Members[Item](),
    ) -> Mapping[str, object]:
        references = [
            materialize_image(member.value) for member in images if member.value is not None
        ]
        vision: list[Any] = []
        latents: list[Any] = []
        if references:
            initialize_inference_process()
            common_upscale = importlib.import_module("dinkster_inference.utils").common_upscale
            for image in references:
                samples = image.movedim(-1, 1)
                height, width = samples.shape[2:]
                vision_scale = math.sqrt(384 * 384 / (width * height))
                vision.append(
                    common_upscale(
                        samples,
                        round(width * vision_scale),
                        round(height * vision_scale),
                        "area",
                        "disabled",
                    ).movedim(1, -1)[..., :3]
                )
                if vae is not None:
                    latent_scale = math.sqrt(1_048_576 / (width * height))
                    latent_width = round(width * latent_scale / 16.0) * 16
                    latent_height = round(height * latent_scale / 16.0) * 16
                    latents.append(
                        vae.encode(
                            common_upscale(
                                samples, latent_width, latent_height, "area", "disabled"
                            ).movedim(1, -1)[..., :3]
                        )
                    )

        positive: Any = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=vision))
        negative: Any = clip.encode_from_tokens_scheduled(clip.tokenize(negative_prompt))
        if latents:
            values = {"reference_latents": latents}
            positive = cast(
                "Any",
                conditioning_set_values(
                    positive,
                    values,
                    append=True,
                ),
            )
            negative = cast(
                "Any",
                conditioning_set_values(
                    negative,
                    values,
                    append=True,
                ),
            )
        return cls.outputs(positive=positive, negative=negative)
