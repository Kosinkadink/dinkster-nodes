"""MiniMax H3 and p-h3 image reference conditioning."""

from __future__ import annotations

import importlib
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CLIP_TYPE,
    CONDITIONING_TYPE,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    LATENT_TYPE,
    VAE_TYPE,
    Formula,
    Group,
    Input,
    Item,
    LatentStream,
    Members,
    MultiStreamLatent,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    StringWidget,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values


def _rounded_size(width: int, height: int, scale: float) -> tuple[int, int]:
    return max(32, round(width * scale / 32) * 32), max(32, round(height * scale / 32) * 32)


def _area_size(width: int, height: int, pixels: int) -> tuple[int, int]:
    return _rounded_size(width, height, min(1.0, math.sqrt(pixels / (width * height))))


def _short_edge_size(width: int, height: int, low: int, high: int) -> tuple[int, int]:
    return _rounded_size(
        width, height, min(max(min(width, height), low), high) / min(width, height)
    )


def _image_refs(
    images: Members[Item],
    vae: Any,
    vision_size: Callable[[int, int], tuple[int, int]],
    vae_size: Callable[[int, int], tuple[int, int]],
) -> tuple[list[Any], list[Any], list[dict[str, Any]]]:
    utils = importlib.import_module("dinkster_inference.utils")

    def resized(image: Any, size: tuple[int, int]) -> Any:
        if (image.shape[2], image.shape[1]) == size:
            return image[..., :3]
        return utils.common_upscale(
            image[..., :3].movedim(-1, 1), *size, "lanczos", "disabled"
        ).movedim(1, -1)

    pictures = [materialize_image(item.value)[:1] for item in images if item.value is not None]
    vision_images: list[Any] = []
    refs: list[dict[str, Any]] = []
    for picture in pictures:
        width, height = picture.shape[2], picture.shape[1]
        vision_images.append(resized(picture, vision_size(width, height)))
        if vae is not None:
            latent = vae.encode(resized(picture, vae_size(width, height)))
            refs.append(
                {
                    "kind": "image",
                    "latent_h": latent.shape[-2],
                    "latent_w": latent.shape[-1],
                    "latent": latent,
                }
            )
    return pictures, vision_images, refs


class MiniMaxH3ImageConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.minimax.mini_max_h3_image_conditioning",
                display_name="MiniMax H3 image conditioning",
                category="model/conditioning/minimax",
                description=(
                    "Text-to-image, or with images an edit guided by them. "
                    "Refer to the images as <Picture 1>, <Picture 2>, ... in the prompt."
                ),
                body=(
                    Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                    Input("vae", TypeExpr.concrete(VAE_TYPE), required=False),
                    Input(
                        "prompt",
                        TypeExpr.concrete(CORE_STRING),
                        widget=StringWidget(multiline=True, dynamic_prompts=True),
                    ),
                    *tuple(
                        Input(
                            name,
                            TypeExpr.concrete(CORE_INT),
                            default=0,
                            widget=NumberWidget(min=0, max=16384, step=32),
                            tooltip="0 follows the first reference, or uses 2048 without images.",
                        )
                        for name in ("width", "height")
                    ),
                    Group(
                        "images",
                        value=Input("image", TypeExpr.concrete(IMAGE_TYPE), required=False),
                        keys=Numbered("image_", start=1),
                        min_members=0,
                        max_members=100,
                    ),
                    Output("positive", TypeExpr.concrete(CONDITIONING_TYPE)),
                    Output(
                        "LATENT",
                        TypeExpr.concrete(LATENT_TYPE),
                        declared_facts={"latent_kind": Formula('"picture"')},
                    ),
                ),
            ),
            "MiniMaxH3ImageConditioning",
        )

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        prompt: str,
        width: int,
        height: int,
        vae: Any = None,
        images: Members[Item] = Members[Item](()),
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")

        def vae_size(w: int, h: int) -> tuple[int, int]:
            return _short_edge_size(w, h, 1024, 2048)

        pictures, vision, refs = _image_refs(
            images, vae, lambda w, h: _short_edge_size(w, h, 1024, 1024), vae_size
        )
        cond = clip.encode_from_tokens_scheduled(
            clip.tokenize(prompt, images=vision, picture_label="Picture %d: ")
        )
        if refs:
            cond = conditioning_set_values(cond, {"minimax_refs": refs})
        if not (width and height):
            size = (
                vae_size(pictures[0].shape[2], pictures[0].shape[1]) if pictures else (2048, 2048)
            )
            width, height = width or size[0], height or size[1]
        latent = torch.zeros(
            (1, 24, 1, height // 16, width // 16), device=management.intermediate_device()
        )
        return cls.outputs(
            positive=cond,
            LATENT={
                "samples": latent,
                "description": {"kind": "picture"},
                "downscale_ratio_spacial": 16,
            },
        )


class PH3ImageConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = MiniMaxH3ImageConditioning.define_schema()
        body = tuple(
            replace(row, max_members=9)
            if isinstance(row, Group)
            else replace(
                row,
                declared_facts={
                    "latent_container": Formula('"av"'),
                    "video_latent_kind": Formula('"picture"'),
                },
            )
            if isinstance(row, Output) and row.id == "LATENT"
            else replace(
                row, tooltip="0 follows the first reference image, or uses 2912 without images."
            )
            if isinstance(row, Input) and row.id in ("width", "height")
            else row
            for row in schema.body
        )
        return with_identity_replacement(
            replace(
                schema,
                node_type="dinkster.minimax.ph3_image_conditioning",
                display_name="PH3 image conditioning",
                body=body,
                replacements=(),
                description=(
                    "Edit the first image using the others as references, or generate from text. "
                    "Use MiniMax H3 sampling shifts of 1.0/1.0."
                ),
            ),
            "PH3ImageConditioning",
        )

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        prompt: str,
        width: int,
        height: int,
        vae: Any = None,
        images: Members[Item] = Members[Item](()),
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        area = (width * height) or 2912**2

        def vae_size(w: int, h: int) -> tuple[int, int]:
            return _area_size(w, h, area)

        pictures, vision, refs = _image_refs(
            images, vae, lambda w, h: _area_size(w, h, 1000000), vae_size
        )
        if pictures:
            prompt = (
                prompt.strip()
                if re.match(r"\s*(Edit <Picture \d+>|subject_definitions:)", prompt)
                else f"Edit <Picture 1>. {prompt}"
            )
        cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=vision))
        if refs:
            cond = conditioning_set_values(cond, {"minimax_refs": refs})
        size = vae_size(pictures[0].shape[2], pictures[0].shape[1]) if pictures else (2912, 2912)
        latent_width, latent_height = width or size[0], height or size[1]
        device = management.intermediate_device()
        return cls.outputs(
            positive=cond,
            LATENT={
                "samples": MultiStreamLatent(
                    (
                        LatentStream(
                            "video",
                            torch.zeros(
                                (1, 24, 1, latent_height // 16, latent_width // 16), device=device
                            ),
                        ),
                        LatentStream("audio", torch.zeros((1, 32, 2, 2), device=device)),
                    )
                ),
                "stream_metadata": {
                    "video": {
                        "description": {"kind": "picture"},
                        "downscale_ratio_spacial": 16,
                    }
                },
            },
        )
