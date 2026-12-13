"""Bernini in-context video and image conditioning."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    Formula,
    Group,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values
from dinkster_pack_helpers.video_latent import empty_video_latent, video_length_note

_CONDITIONING = TypeExpr.concrete(CONDITIONING_TYPE)

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)

_INT = TypeExpr.concrete(CORE_INT)

_LATENT = TypeExpr.concrete(LATENT_TYPE)

_VAE = TypeExpr.concrete(VAE_TYPE)


def _integer(name: str, default: int, minimum: int, maximum: int, step: int | None) -> Input:
    return Input(
        name,
        _INT,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def _resize_long_edge(image: object, max_size: int) -> Any:
    pixels = materialize_image(image)
    height, width = pixels.shape[1:3]
    scale = min(max_size / max(height, width), 1.0)
    resized_height = max(16, round(height * scale / 16) * 16)
    resized_width = max(16, round(width * scale / 16) * 16)
    utils = importlib.import_module("dinkster_inference.utils")
    return utils.common_upscale(
        pixels[..., :3].movedim(-1, 1), resized_width, resized_height, "area", "disabled"
    ).movedim(1, -1)


class BerniniConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.bernini_conditioning",
            display_name="Bernini Conditioning",
            category="model/conditioning/bernini",
            description=(
                "Conditioning node for Bernini in-context video/image conditioning. It can be used "
                "for t2v, v2v, rv2v, r2v, and ads2v. Reference images are encoded at their own "
                "native aspect ratio."
            ),
            body=(
                Input("positive", _CONDITIONING),
                Input("negative", _CONDITIONING),
                Input("vae", _VAE),
                _integer("width", 832, 16, 8192, 16),
                _integer("height", 480, 16, 8192, 16),
                Input(
                    "length",
                    _INT,
                    default=81,
                    widget=NumberWidget(min=1, max=8192, step=4),
                    value_note=video_length_note(4),
                ),
                _integer("batch_size", 1, 1, 4096, None),
                Input("source_video", _IMAGE, required=False),
                Input("reference_video", _IMAGE, required=False),
                Group(
                    "reference_images",
                    value=Input("reference_image", _IMAGE, required=False),
                    min_members=0,
                    max_members=8,
                    keys=Numbered("reference_image_", start=0),
                ),
                Input(
                    "ref_max_size",
                    _INT,
                    default=848,
                    required=False,
                    widget=NumberWidget(min=16, max=8192, step=16),
                ),
                Output("positive", _CONDITIONING),
                Output("negative", _CONDITIONING),
                Output("latent", _LATENT, declared_facts={"latent_kind": Formula('"video"')}),
            ),
        )
        return with_identity_replacement(schema, "BerniniConditioning")

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        vae: Any,
        width: int,
        height: int,
        length: int,
        batch_size: int,
        source_video: object | None = None,
        reference_video: object | None = None,
        reference_images: Members[Item] = Members[Item](),
        ref_max_size: int = 848,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        latent = empty_video_latent(batch_size, 16, length, 4, height, width, 8)
        context: list[Any] = []
        utils = importlib.import_module("dinkster_inference.utils")
        if source_video is not None:
            source = materialize_image(source_video)[:length, :, :, :3]
            source = utils.common_upscale(
                source.movedim(-1, 1), width, height, "area", "center"
            ).movedim(1, -1)
            context.append(vae.encode(source))
        if reference_video is not None:
            context.append(
                vae.encode(
                    _resize_long_edge(materialize_image(reference_video)[:length], ref_max_size)
                )
            )
        for member in reference_images:
            images = member.value
            if images is None:
                continue
            pixels = materialize_image(images)
            for index in range(pixels.shape[0]):
                context.append(
                    vae.encode(_resize_long_edge(pixels[index : index + 1], ref_max_size))
                )
        if not context:
            return cls.outputs(positive=positive, negative=negative, latent=latent)
        values = {"context_latents": context}
        return cls.outputs(
            positive=conditioning_set_values(positive, values),
            negative=conditioning_set_values(negative, values),
            latent=latent,
        )
