"""Qwen, Z-Image, and USO image-control model patches."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import MASK as _MASK
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import MODEL_PATCH as _MODEL_PATCH
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.diffsynth_control import apply_image_control


def _range() -> tuple[Input, Input]:
    return (
        Input(
            "start_percent",
            _FLOAT,
            default=0.0,
            required=False,
            widget=NumberWidget(min=0.0, max=1.0, step=0.001),
        ),
        Input(
            "end_percent",
            _FLOAT,
            default=1.0,
            required=False,
            widget=NumberWidget(min=0.0, max=1.0, step=0.001),
        ),
    )


class ZImageFunControlnet(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.z_image_fun_controlnet",
            display_name="Apply Fun ControlNet",
            category="model/patch",
            search_terms=(
                "z-image controlnet",
                "qwen image 2.1 controlnet",
                "controlnet union",
                "fun controlnet",
            ),
            body=(
                Input("model", _MODEL),
                Input("model_patch", _MODEL_PATCH),
                Input("vae", _VAE),
                Input(
                    "strength",
                    _FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=-10.0, max=10.0, step=0.01),
                ),
                Input("image", _IMAGE, required=False),
                Input("inpaint_image", _IMAGE, required=False),
                Input("mask", _MASK, required=False),
                Section("advanced", label="Active Range", collapsed=True, rows=(*_range(),)),
                Output("MODEL", _MODEL),
            ),
        )
        return with_identity_replacement(schema, "ZImageFunControlnet")

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        model_patch: Any,
        vae: Any,
        image: object | None = None,
        strength: float = 1.0,
        inpaint_image: object | None = None,
        mask: object | None = None,
        start_percent: float = 0.0,
        end_percent: float = 1.0,
    ) -> Mapping[str, object]:
        patched = apply_image_control(
            model=model,
            model_patch=model_patch,
            vae=vae,
            image=image,
            strength=strength,
            inpaint_image=inpaint_image,
            mask=mask,
            start_percent=start_percent,
            end_percent=end_percent,
        )
        return cls.outputs(MODEL=patched)
