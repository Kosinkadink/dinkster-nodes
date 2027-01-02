"""Perpendicular negative guidance nodes backed by the pinned sampler."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import GUIDER as _GUIDER
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL


def _inference_modules() -> tuple[Any, Any]:
    initialize_inference_process()
    return (
        importlib.import_module("dinkster_inference.samplers"),
        importlib.import_module("dinkster_pack_helpers.conditioning"),
    )


def _perp_neg(
    noise_pred_pos: Any,
    noise_pred_neg: Any,
    noise_pred_empty: Any,
    neg_scale: float,
    cond_scale: float,
) -> Any:
    torch = importlib.import_module("torch")
    positive = noise_pred_pos - noise_pred_empty
    negative = noise_pred_neg - noise_pred_empty
    perpendicular = (
        negative - (torch.mul(negative, positive).sum() / torch.norm(positive).pow(2)) * positive
    )
    return noise_pred_empty + cond_scale * (positive - perpendicular * neg_scale)


class PerpNegGuider(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.perp_neg_guider",
                display_name="Perp-Neg Guider",
                category="experimental",
                body=(
                    Input("model", _MODEL),
                    Input("positive", _CONDITIONING),
                    Input("negative", _CONDITIONING),
                    Input("empty_conditioning", _CONDITIONING),
                    Input(
                        "cfg",
                        _FLOAT,
                        default=8.0,
                        widget=NumberWidget(min=0.0, max=100.0, step=0.1, precision=2),
                    ),
                    Section(
                        "advanced",
                        label="Negative Strength",
                        collapsed=True,
                        rows=(
                            Input(
                                "neg_scale",
                                _FLOAT,
                                default=1.0,
                                widget=NumberWidget(min=0.0, max=100.0, step=0.01),
                            ),
                        ),
                    ),
                    Output("GUIDER", _GUIDER),
                ),
            ),
            "PerpNegGuider",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        positive: Any,
        negative: Any,
        empty_conditioning: Any,
        cfg: float,
        neg_scale: float,
    ) -> Mapping[str, object]:
        samplers, node_helpers = _inference_modules()

        class GuiderPerpNeg(samplers.CFGGuider):
            def set_conds(self, positive: Any, negative: Any, empty: Any) -> None:
                empty = node_helpers.conditioning_set_values(empty, {"prompt_type": "negative"})
                self.inner_set_conds(
                    {"positive": positive, "empty_negative_prompt": empty, "negative": negative}
                )

            def set_cfg(self, cfg: float, neg_scale: float) -> None:
                self.cfg = cfg
                self.neg_scale = neg_scale

            def predict_noise(
                self,
                x: Any,
                timestep: Any,
                model_options: dict[str, Any] | None = None,
                seed: Any = None,
            ) -> Any:
                if model_options is None:
                    model_options = {}
                positive_cond = self.conds.get("positive")
                negative_cond = self.conds.get("negative")
                empty_cond = self.conds.get("empty_negative_prompt")
                if not model_options.get("disable_cfg1_optimization", False) and math.isclose(
                    self.neg_scale, 0.0
                ):
                    negative_cond = None
                    if math.isclose(self.cfg, 1.0):
                        empty_cond = None
                conds = [positive_cond, negative_cond, empty_cond]
                output = samplers.calc_cond_batch(
                    self.inner_model, conds, x, timestep, model_options
                )
                for callback in model_options.get("sampler_pre_cfg_function", []):
                    output = callback(
                        {
                            "conds": conds,
                            "conds_out": output,
                            "cond_scale": self.cfg,
                            "timestep": timestep,
                            "input": x,
                            "sigma": timestep,
                            "model": self.inner_model,
                            "model_options": model_options,
                        }
                    )
                positive_noise, negative_noise, empty_noise = output
                result = _perp_neg(
                    positive_noise, negative_noise, empty_noise, self.neg_scale, self.cfg
                )
                for callback in model_options.get("sampler_post_cfg_function", []):
                    result = callback(
                        {
                            "denoised": result,
                            "cond": positive_cond,
                            "uncond": negative_cond,
                            "cond_scale": self.cfg,
                            "model": self.inner_model,
                            "uncond_denoised": negative_noise,
                            "cond_denoised": positive_noise,
                            "sigma": timestep,
                            "model_options": model_options,
                            "input": x,
                            "empty_cond": empty_cond,
                            "empty_cond_denoised": empty_noise,
                        }
                    )
                return result

        guider = GuiderPerpNeg(model)
        guider.set_conds(positive, negative, empty_conditioning)
        guider.set_cfg(cfg, neg_scale)
        return cls.outputs(GUIDER=guider)
