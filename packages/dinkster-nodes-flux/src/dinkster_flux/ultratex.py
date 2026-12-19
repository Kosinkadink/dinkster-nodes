"""UltraTex normal-atlas and per-view image conditioning."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    IMAGE_TYPE,
    MASK_TYPE,
    VAE_TYPE,
    Choice,
    Input,
    Node,
    NodeSchema,
    Option,
    Output,
    Record,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.conditioning import conditioning_set_values

_VIEW_GRID = [(0, 0), (0, 2), (1, 0), (0, 1), (1, 1), (1, 2)]
_VIEW_NAMES = ("front", "right", "back", "left", "top", "bottom")


class UltraTexConditioning(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.flux.ultra_tex_conditioning",
                display_name="UltraTex Conditioning",
                category="3d/texturing",
                description=(
                    "Paint a reference image's look onto a mesh with FLUX.2 Klein 9B and the "
                    "UltraTex LoRA. Use four side-view world normals, optionally with top and "
                    "bottom views, then bake the generated views onto the mesh."
                ),
                body=(
                    Input("conditioning", TypeExpr.concrete(CONDITIONING_TYPE)),
                    Input("vae", TypeExpr.concrete(VAE_TYPE)),
                    Input("normals", TypeExpr.concrete(IMAGE_TYPE)),
                    Input("masks", TypeExpr.concrete(MASK_TYPE)),
                    Input("reference", TypeExpr.concrete(IMAGE_TYPE)),
                    Input("reference_mask", TypeExpr.concrete(MASK_TYPE), required=False),
                    Choice(
                        "extra_views",
                        options=(
                            Option("off"),
                            Option(
                                "on",
                                rows=tuple(
                                    Input(name, TypeExpr.concrete(IMAGE_TYPE), required=False)
                                    for name in _VIEW_NAMES[1:]
                                ),
                            ),
                        ),
                    ),
                    Output("CONDITIONING", TypeExpr.concrete(CONDITIONING_TYPE)),
                ),
                occupies=("gpu",),
            ),
            "UltraTexConditioning",
        )

    @classmethod
    def execute(
        cls,
        *,
        conditioning: Sequence[Sequence[Any]],
        vae: Any,
        normals: object,
        masks: object,
        reference: object,
        extra_views: Record,
        reference_mask: object = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        utils = importlib.import_module("dinkster_inference.utils")
        views_to_grid = importlib.import_module("dinkster_inference.ldm.flux.model").views_to_grid
        normal_images = materialize_image(normals)
        view_masks = materialize_image(masks)
        count, height, width = normal_images.shape[:3]
        if count not in (4, 6) or view_masks.shape[0] != count:
            raise ValueError(
                "UltraTex needs four side views or six canonical views, "
                f"got {count} normal images and {view_masks.shape[0]} masks."
            )
        grid = _VIEW_GRID[:count]

        def resize_mask(mask: Any, image: Any) -> Any:
            return utils.common_upscale(
                mask.to(image)[:, None], image.shape[2], image.shape[1], "bilinear", "disabled"
            )[:, 0]

        def on_white(image: Any, mask: Any) -> Any:
            return image[..., :3] * mask[..., None] + (1.0 - mask[..., None])

        view_masks = resize_mask(view_masks, normal_images)
        normal_images = normal_images[..., :3].clone()
        normal_images[..., 1] = 1.0 - normal_images[..., 1]
        atlas = views_to_grid(vae.encode(on_white(normal_images, view_masks)), grid)
        ref = materialize_image(reference)[:1]
        ref_mask = (
            torch.ones_like(ref[..., 0])
            if reference_mask is None
            else resize_mask(materialize_image(reference_mask)[:1], ref)
        )
        ref_latents = [atlas, vae.encode(on_white(ref, ref_mask))]
        ref_masks = [views_to_grid(view_masks[:, None], grid)[:, 0], ref_mask]
        ref_views = [None, 0]
        for index, name in enumerate(_VIEW_NAMES[1:count], 1):
            value = extra_views.get(name)
            if value is not None:
                image = materialize_image(value)[:1]
                mask = resize_mask(view_masks[index : index + 1], image)
                ref_latents.append(vae.encode(on_white(image, mask)))
                ref_masks.append(mask)
                ref_views.append(index)
        return cls.outputs(
            CONDITIONING=conditioning_set_values(
                conditioning,
                {
                    "reference_latents": ref_latents,
                    "reference_latents_method": "index",
                    "view_grid": grid,
                    "token_masks": {"target": view_masks, "refs": ref_masks},
                    "reference_views": ref_views,
                    "background_latent": vae.encode(torch.zeros((1, height, width, 3))),
                },
            )
        )
