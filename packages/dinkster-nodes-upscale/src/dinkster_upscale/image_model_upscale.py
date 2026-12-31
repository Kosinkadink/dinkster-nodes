"""Native tiled image upscaling with a resident single-image model."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    ComboWidget,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import UPSCALE_MODEL as _UPSCALE_MODEL


class ImageUpscaleWithModel(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.upscale.image_upscale_with_model",
            display_name="Upscale Image (using Model)",
            tables={
                "shared_compute_v1": {
                    "scratch": "512 * 512 * 3 * 4 * 384 * upscale_model.scale",
                    "outputs": {
                        "IMAGE": (
                            "image.pixels * max(image.channels, 3) * 4 "
                            "* upscale_model.scale * upscale_model.scale"
                        )
                    },
                }
            },
            category="image/upscaling",
            search_terms=(
                "upscale",
                "upscaler",
                "upsc",
                "enlarge image",
                "super resolution",
                "hires",
                "superres",
                "increase resolution",
            ),
            body=(
                Input("upscale_model", _UPSCALE_MODEL),
                Input("image", _IMAGE),
                Output("IMAGE", _IMAGE),
            ),
            occupies=("gpu",),
        )
        schema = with_identity_replacement(schema, "ImageUpscaleWithModel")
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "ImageUpscaleWithModelBatched",
                    migration=ReplacementMigration(
                        ("per_batch", "downscale_ratio", "downscale_method", "precision")
                    ),
                    source_body=(
                        Input("upscale_model", _UPSCALE_MODEL),
                        Input("images", _IMAGE),
                        Input("per_batch", TypeExpr.concrete(CORE_INT), default=16),
                        Input(
                            "downscale_ratio",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=1.0,
                            widget=NumberWidget(min=0.01, max=1.0, step=0.01),
                        ),
                        Input(
                            "downscale_method",
                            TypeExpr.concrete(CORE_COMBO),
                            default="lanczos",
                            widget=ComboWidget(
                                ("nearest-exact", "bilinear", "area", "bicubic", "lanczos")
                            ),
                        ),
                        Input(
                            "precision",
                            TypeExpr.concrete(CORE_COMBO),
                            default="float32",
                            widget=ComboWidget(("float32", "float16", "bfloat16")),
                        ),
                        Output("IMAGE", _IMAGE),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=(
                                ReplacementPredicate.all_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected("downscale_ratio")
                                    ),
                                    ReplacementPredicate.value_equals("downscale_ratio", 1.0),
                                )
                                if not downscale
                                else None
                            ),
                            nodes=(
                                {
                                    "resize": ReplacementNode("dinkster.image.resize"),
                                    "info": ReplacementNode("dinkster.image.info"),
                                    "ratio": ReplacementNode("dinkster.utilities.primitive_float"),
                                    **{
                                        side: ReplacementNode("dinkster.utilities.math_expression")
                                        for side in ("width", "height")
                                    },
                                }
                                if downscale
                                else {}
                            ),
                            inputs={
                                "upscale_model": MappingSource.copy("upscale_model"),
                                "image": MappingSource.copy("images"),
                                **(
                                    {
                                        "ratio:value": MappingSource.copy("downscale_ratio"),
                                        "resize:method": MappingSource.copy("downscale_method"),
                                        **{
                                            f"{side}:expression": MappingSource.constant("a * b")
                                            for side in ("width", "height")
                                        },
                                    }
                                    if downscale
                                    else {}
                                ),
                            },
                            slot_variants={"resize:to": "size", "resize:to.fit": "stretch"}
                            if downscale
                            else {},
                            input_families={
                                f"{side}:values": InputFamilyMapping.from_members(
                                    *(InputFamilyMember.build(key, inputs={}) for key in ("a", "b"))
                                )
                                for side in ("width", "height")
                            }
                            if downscale
                            else {},
                            links=(
                                ReplacementLink("IMAGE", "info:image"),
                                ReplacementLink("info:image", "resize:input"),
                                *(
                                    link
                                    for side in ("width", "height")
                                    for link in (
                                        ReplacementLink(f"info:{side}", f"{side}:values.a"),
                                        ReplacementLink("ratio:FLOAT", f"{side}:values.b"),
                                        ReplacementLink(f"{side}:INT", f"resize:to.{side}"),
                                    )
                                ),
                            )
                            if downscale
                            else (),
                            outputs={"resize:output" if downscale else "IMAGE": "IMAGE"},
                            warning="The precision choice is not preserved.",
                        )
                        for downscale in (False, True)
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, upscale_model: Any, image: Any) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        utils = importlib.import_module("dinkster_inference.utils")
        image = materialize_image(image)
        device = upscale_model.patcher.load_device
        alpha = None
        if image.shape[-1] == 4:
            alpha = image[..., 3:4]
            image = image[..., :3]
        memory_required = (
            (512 * 512 * 3) * image.element_size() * max(upscale_model.scale, 1.0) * 384.0
        )
        memory_required += image.nelement() * image.element_size()
        management.load_models_gpu(
            [upscale_model.patcher], memory_required=memory_required, force_full_load=True
        )
        in_img = image.movedim(-1, -3).to(device)
        tile, overlap = 512, 32
        output_device = management.intermediate_device()

        def upscale(value: Any) -> Any:
            return upscale_model(value.float())

        while True:
            try:
                steps = in_img.shape[0] * utils.get_tiled_scale_steps(
                    in_img.shape[3], in_img.shape[2], tile_x=tile, tile_y=tile, overlap=overlap
                )
                scaled = utils.tiled_scale(
                    in_img,
                    upscale,
                    tile_x=tile,
                    tile_y=tile,
                    overlap=overlap,
                    upscale_amount=upscale_model.scale,
                    pbar=utils.ProgressBar(steps),
                    output_device=output_device,
                )
                break
            except Exception as error:
                management.raise_non_oom(error)
                tile //= 2
                if tile < 128:
                    raise
        scaled = torch.clamp(scaled.movedim(-3, -1), min=0, max=1.0).to(
            management.intermediate_dtype()
        )
        if alpha is not None:
            alpha = utils.common_upscale(
                alpha.movedim(-1, -3).to(scaled),
                scaled.shape[2],
                scaled.shape[1],
                "bilinear",
                "disabled",
            )
            scaled = torch.cat((scaled, alpha.movedim(-3, -1)), dim=-1)
        return cls.outputs(IMAGE=scaled)
