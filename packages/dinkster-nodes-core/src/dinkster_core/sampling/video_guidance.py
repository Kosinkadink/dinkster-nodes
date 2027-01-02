"""Video CFG guidance patches from ComfyUI video model nodes."""

from __future__ import annotations

import importlib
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
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL


def _schema(node_type: str, display_name: str) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category="model/sampling/guiders",
        body=(
            Input("model", _MODEL),
            Section(
                "advanced",
                label="Minimum CFG",
                collapsed=True,
                rows=(
                    Input(
                        "min_cfg",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=0.0, max=100.0, step=0.5, precision=2),
                    ),
                ),
            ),
            Output("MODEL", _MODEL),
        ),
    )


class VideoLinearCFGGuidance(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema("dinkster.sampling.video_linear_cfg_guidance", "Video Linear CFG Guidance"),
            "VideoLinearCFGGuidance",
        )

    @classmethod
    def execute(cls, *, model: Any, min_cfg: float) -> Mapping[str, object]:
        def linear_cfg(args: dict[str, Any]) -> Any:
            torch = importlib.import_module("torch")
            cond = args["cond"]
            uncond = args["uncond"]
            cond_scale = args["cond_scale"]
            scale = torch.linspace(min_cfg, cond_scale, cond.shape[0], device=cond.device).reshape(
                (cond.shape[0], 1, 1, 1)
            )
            return uncond + scale * (cond - uncond)

        patched = model.clone()
        patched.set_model_sampler_cfg_function(linear_cfg)
        return cls.outputs(MODEL=patched)


class VideoTriangleCFGGuidance(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema("dinkster.sampling.video_triangle_cfg_guidance", "Video Triangle CFG Guidance"),
            "VideoTriangleCFGGuidance",
        )

    @classmethod
    def execute(cls, *, model: Any, min_cfg: float) -> Mapping[str, object]:
        def triangle_cfg(args: dict[str, Any]) -> Any:
            torch = importlib.import_module("torch")
            cond = args["cond"]
            uncond = args["uncond"]
            cond_scale = args["cond_scale"]
            period = 1.0
            values = torch.linspace(0, 1, cond.shape[0], device=cond.device)
            values = 2 * (values / period - torch.floor(values / period + 0.5)).abs()
            scale = (values * (cond_scale - min_cfg) + min_cfg).reshape((cond.shape[0], 1, 1, 1))
            return uncond + scale * (cond - uncond)

        patched = model.clone()
        patched.set_model_sampler_cfg_function(triangle_cfg)
        return cls.outputs(MODEL=patched)
