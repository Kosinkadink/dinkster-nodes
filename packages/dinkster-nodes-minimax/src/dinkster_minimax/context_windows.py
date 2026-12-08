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
from dinkster_models.context_windows import ContextWindowsManual


class MiniMaxH3ContextWindows(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        integer = TypeExpr.concrete(CORE_INT)
        boolean = TypeExpr.concrete(CORE_BOOLEAN)
        model = TypeExpr.concrete(MODEL_TYPE)
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.minimax.mini_max_h3_context_windows",
                display_name="MiniMax H3 context windows",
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
    ) -> Mapping[str, object]:
        length = 2 if context_length <= 5 else ((context_length - 5) // 17) * 5 + 2
        overlap = 2 if context_overlap <= 5 else ((context_overlap - 5) // 17) * 5 + 2
        return ContextWindowsManual.execute(
            model=model,
            context_length=length,
            context_overlap=min(overlap, length - 5),
            context_schedule="standard_static",
            context_stride=1,
            closed_loop=False,
            fuse_method=fuse_method,
            dim=2,
            freenoise=freenoise,
            split_conds_to_windows=split_conds_to_windows,
            causal_window_fix=False,
        )
