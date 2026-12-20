"""Chroma Radiance model options applied over a sigma range."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    BooleanWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL


class ChromaRadianceOptions(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.misc.models.chroma_radiance_options",
            category="model/patch/chroma radiance",
            description="Allows setting advanced options for the Chroma Radiance model.",
            body=(
                Input("model", _MODEL),
                Input(
                    "preserve_wrapper",
                    _BOOLEAN,
                    default=True,
                    tooltip=(
                        "When enabled, delegates to an existing model function wrapper "
                        "if it exists. "
                        "Generally should be left enabled."
                    ),
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input(
                            "start_sigma",
                            _FLOAT,
                            default=1.0,
                            tooltip="First sigma that these options will be in effect.",
                            widget=NumberWidget(min=0.0, max=1.0),
                        ),
                        Input(
                            "end_sigma",
                            _FLOAT,
                            default=0.0,
                            tooltip="Last sigma that these options will be in effect.",
                            widget=NumberWidget(min=0.0, max=1.0),
                        ),
                        Input(
                            "nerf_tile_size",
                            _INT,
                            default=-1,
                            tooltip=(
                                "Allows overriding the default NeRF tile size. -1 means use the "
                                "default (32). "
                                "0 means use non-tiling mode (may require a lot of VRAM)."
                            ),
                            widget=NumberWidget(min=-1),
                        ),
                        Input(
                            "force_sequential_txt_ids",
                            _BOOLEAN,
                            default=False,
                            tooltip=(
                                "Force usage of sequential text token IDs instead of zeroes. "
                                "Should be "
                                "used for checkpoints from 2026-05-22 to 2026-06-01 that are "
                                "trained "
                                "in this way but do "
                                "not contain the __sequential__ key in the state dict."
                            ),
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Output("MODEL", _MODEL),
            ),
            display_name="Chroma Radiance Options",
        )
        return with_identity_replacement(schema, "ChromaRadianceOptions")

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        preserve_wrapper: bool,
        start_sigma: float,
        end_sigma: float,
        nerf_tile_size: int,
        force_sequential_txt_ids: bool,
    ) -> Mapping[str, object]:
        radiance_options: dict[str, object] = {}
        if nerf_tile_size >= 0:
            radiance_options["nerf_tile_size"] = nerf_tile_size
        if force_sequential_txt_ids:
            radiance_options["use_sequential_txt_ids"] = True
        if not radiance_options:
            return cls.outputs(MODEL=model)

        old_wrapper = model.model_options.get("model_function_wrapper")

        def model_function_wrapper(apply_model: Any, args: dict[str, Any]) -> Any:
            c = args["c"].copy()
            sigma = args["timestep"].max().detach().cpu().item()
            if end_sigma <= sigma <= start_sigma:
                transformer_options = c.get("transformer_options", {}).copy()
                transformer_options["chroma_radiance_options"] = radiance_options.copy()
                c["transformer_options"] = transformer_options
            if preserve_wrapper and old_wrapper:
                return old_wrapper(apply_model, args | {"c": c})
            return apply_model(args["input"], args["timestep"], **c)

        patched = model.clone()
        patched.set_model_unet_function_wrapper(model_function_wrapper)
        return cls.outputs(MODEL=patched)
