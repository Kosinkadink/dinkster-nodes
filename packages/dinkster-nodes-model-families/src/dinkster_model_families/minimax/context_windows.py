"""MiniMax H3 context windows aligned to joint video/audio chunks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_INT,
    MODEL_TYPE,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    with_identity_replacement,
)
from dinkster_pack_helpers.context_windows import apply_context_windows

from .minimax_h3_latent import video_latent_frames


class MiniMaxH3ContextWindows(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        boolean = TypeExpr.concrete(CORE_BOOLEAN)
        model = TypeExpr.concrete(MODEL_TYPE)
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.minimax.mini_max_h3_context_windows",
                display_name="MiniMax H3 Context Windows",
                category="model/patch/minimax",
                description=(
                    "Windows start on the model's 17-frame chunks to keep video and audio in sync."
                ),
                body=(
                    Input("model", model),
                    Input(
                        "context_length",
                        integer,
                        default=124,
                        widget=NumberWidget(min=22, max=16384, step=17),
                        tooltip="Window length in real frames, on the 17n + 5 frame grid.",
                    ),
                    Input(
                        "context_overlap",
                        integer,
                        default=39,
                        widget=NumberWidget(min=5, step=17),
                        tooltip="Window overlap in real frames, on the 17n + 5 frame grid.",
                    ),
                    Input(
                        "fuse_method",
                        TypeExpr.concrete(CORE_COMBO),
                        default="pyramid",
                        widget=ComboWidget(("pyramid", "relative", "flat", "overlap-linear")),
                    ),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input("freenoise", boolean, default=True),
                            Input("split_conds_to_windows", boolean, default=False),
                            Input(
                                "sequential_steps",
                                integer,
                                default=0,
                                widget=NumberWidget(min=0, max=10000),
                                tooltip=(
                                    "Start windows in order before sampling them together. "
                                    "Replaces FreeNoise when above zero."
                                ),
                            ),
                            Input(
                                "carry_frames",
                                integer,
                                default=5,
                                widget=NumberWidget(min=5, max=16384, step=17),
                                tooltip=(
                                    "Video frames held from the end of the previous window "
                                    "during sequential steps, up to the overlap."
                                ),
                            ),
                        ),
                    ),
                    Output("MODEL", model),
                ),
            ),
            "MiniMaxH3ContextWindows",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        context_length: int,
        context_overlap: int,
        fuse_method: str,
        freenoise: bool,
        split_conds_to_windows: bool = False,
        sequential_steps: int = 0,
        carry_frames: int = 5,
    ) -> Mapping[str, object]:
        length = video_latent_frames(context_length)
        overlap = video_latent_frames(context_overlap)
        model = apply_context_windows(
            model=model,
            context_length=length,
            context_overlap=min(overlap, length - 5),
            context_schedule="standard_static",
            context_stride=1,
            closed_loop=False,
            fuse_method=fuse_method,
            dim=2,
            freenoise=freenoise and sequential_steps == 0,
            sequential_steps=sequential_steps,
            sequential_carry=video_latent_frames(carry_frames),
            split_conds_to_windows=split_conds_to_windows,
            causal_window_fix=False,
        )
        return cls.outputs(MODEL=model)
