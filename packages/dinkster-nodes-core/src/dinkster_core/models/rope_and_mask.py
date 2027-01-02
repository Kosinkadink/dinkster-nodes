"""ROPE geometry and timestep-dependent denoise-mask model patches."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from typing import Any

from dinkster_api.v1 import (
    CORE_FLOAT,
    LATENT_TYPE,
    MASK_TYPE,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeExpr,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL


class ScaleROPE(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.scale_rope",
                category="model/patch",
                description="Scale and shift the ROPE of the model.",
                body=(
                    Input("model", _MODEL),
                    Section(
                        "advanced",
                        label="Axis Transform",
                        collapsed=True,
                        rows=(
                            *(
                                Input(
                                    name,
                                    TypeExpr.concrete(CORE_FLOAT),
                                    default=0.0 if name.startswith("shift") else 1.0,
                                    widget=NumberWidget(
                                        min=-256.0 if name.startswith("shift") else 0.0,
                                        max=256.0 if name.startswith("shift") else 100.0,
                                        step=0.1,
                                    ),
                                )
                                for name in (
                                    "scale_x",
                                    "shift_x",
                                    "scale_y",
                                    "shift_y",
                                    "scale_t",
                                    "shift_t",
                                )
                            ),
                        ),
                    ),
                    Output("MODEL", _MODEL),
                ),
                display_name="Scale ROPE",
            ),
            "ScaleROPE",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        scale_x: float,
        shift_x: float,
        scale_y: float,
        shift_y: float,
        scale_t: float,
        shift_t: float,
    ) -> Mapping[str, object]:
        patched = model.clone()
        patched.set_model_rope_options(scale_x, shift_x, scale_y, shift_y, scale_t, shift_t)
        return cls.outputs(MODEL=patched)


class DifferentialDiffusion(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.differential_diffusion",
                display_name="Differential Diffusion",
                category="experimental",
                search_terms=("inpaint gradient", "variable denoise strength"),
                body=(
                    Input("model", _MODEL),
                    Input(
                        "strength",
                        TypeExpr.concrete(CORE_FLOAT),
                        default=1.0,
                        required=False,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    ),
                    Output("MODEL", _MODEL),
                ),
            ),
            "DifferentialDiffusion",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "DifferentialDiffusionAdvanced",
                    source_body=(
                        Input("model", _MODEL),
                        Input("samples", TypeExpr.concrete(LATENT_TYPE)),
                        Input("mask", TypeExpr.concrete(MASK_TYPE)),
                        Input(
                            "multiplier",
                            TypeExpr.concrete(CORE_FLOAT),
                            default=1.0,
                            widget=NumberWidget(min=-10.0, max=10.0, step=0.001),
                        ),
                        Output("MODEL", _MODEL),
                        Output("LATENT", TypeExpr.concrete(LATENT_TYPE)),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("multiplier")
                                ),
                                ReplacementPredicate.value_equals("multiplier", 1.0),
                            )
                            if unchanged
                            else None,
                            nodes={
                                "mask": ReplacementNode("dinkster.latent.set_latent_noise_mask"),
                            },
                            inputs={
                                "model": MappingSource.link("model"),
                                "strength": MappingSource.constant(1.0),
                                "mask:samples": MappingSource.link("samples"),
                                "mask:mask": MappingSource.link("mask"),
                            },
                            outputs={"MODEL": "MODEL", "mask:LATENT": "LATENT"},
                            discard_inputs=("multiplier",),
                            warning="" if unchanged else "The mask multiplier is not kept.",
                            warning_inputs=() if unchanged else ("multiplier",),
                        )
                        for unchanged in (True, False)
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, model: Any, strength: float = 1.0) -> Mapping[str, object]:
        patched = model.clone()
        patched.set_model_denoise_mask_function(partial(cls.forward, strength=strength))
        return cls.outputs(MODEL=patched)

    @classmethod
    def forward(
        cls, sigma: Any, denoise_mask: Any, extra_options: Mapping[str, Any], strength: float
    ) -> Any:
        sampling = extra_options["model"].inner_model.model_sampling
        step_sigmas = extra_options["sigmas"]
        sigma_to = sampling.sigma_min
        if step_sigmas[-1] > sigma_to:
            sigma_to = step_sigmas[-1]
        ts_from = sampling.timestep(step_sigmas[0])
        ts_to = sampling.timestep(sigma_to)
        current_ts = sampling.timestep(sigma[0])
        threshold = (current_ts - ts_to) / (ts_from - ts_to)
        binary_mask = (denoise_mask >= threshold).to(denoise_mask.dtype)
        if strength and strength < 1:
            return strength * binary_mask + (1 - strength) * denoise_mask
        return binary_mask
