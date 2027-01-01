from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    BooleanWidget,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    with_identity_replacement,
)
from dinkster_pack_helpers.context_windows import apply_context_windows
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL

_SCHEDULES = ("standard_static", "standard_uniform", "looped_uniform", "batched")

_FUSE_METHODS = ("pyramid", "relative", "flat", "overlap-linear")


class LTXVContextWindows(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_context_windows",
            display_name="LTXV Context Windows",
            category="model/patch/ltxv",
            description="Set context windows for LTXV-like models.",
            body=(
                Input("model", _MODEL),
                Input(
                    "context_length",
                    _INT,
                    default=145,
                    widget=NumberWidget(min=1, max=16384, step=8),
                ),
                Input("context_overlap", _INT, default=40, widget=NumberWidget(min=0, step=8)),
                Input(
                    "context_schedule",
                    _COMBO,
                    default="standard_uniform",
                    widget=ComboWidget(_SCHEDULES),
                ),
                Input("fuse_method", _COMBO, default="pyramid", widget=ComboWidget(_FUSE_METHODS)),
                Input(
                    "retain_first_frame",
                    _BOOLEAN,
                    default=False,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Section(
                    "advanced",
                    label="Advanced",
                    collapsed=True,
                    rows=(
                        Input("context_stride", _INT, default=1, widget=NumberWidget(min=1)),
                        Input(
                            "closed_loop",
                            _BOOLEAN,
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Input(
                            "freenoise",
                            _BOOLEAN,
                            default=True,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Input(
                            "split_conds_to_windows",
                            _BOOLEAN,
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                    ),
                ),
                Output("MODEL", _MODEL),
            ),
        )
        return with_identity_replacement(schema, "LTXVContextWindows")

    @classmethod
    def execute(
        cls,
        *,
        context_length: int,
        context_overlap: int,
        retain_first_frame: bool = False,
        **kwargs: Any,
    ) -> Mapping[str, object]:
        retain = "0" if retain_first_frame else ""
        model = apply_context_windows(
            context_length=max(((context_length - 1) // 8) + 1, 1),
            context_overlap=max(context_overlap // 8, 0),
            dim=2,
            cond_retain_index_list=retain,
            latent_retain_index_list=retain,
            **kwargs,
        )
        return cls.outputs(MODEL=model)
