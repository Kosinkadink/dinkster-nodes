"""Native context-window model patches."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    BooleanWidget,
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
    StringWidget,
    ValueTransform,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import STRING as _STRING

_SCHEDULES = ("standard_static", "standard_uniform", "looped_uniform", "batched")


_FUSE_METHODS = ("pyramid", "relative", "flat", "overlap-linear")


def _context_windows() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.context_windows")


class ContextWindowsManual(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.context_windows_manual",
                display_name="Context Windows (Manual)",
                category="model/patch",
                description="Manually set context windows.",
                body=(
                    Input("model", _MODEL),
                    Input("context_length", _INT, default=16, widget=NumberWidget(min=1)),
                    Input("context_overlap", _INT, default=4, widget=NumberWidget(min=0)),
                    Input(
                        "context_schedule",
                        _COMBO,
                        default="standard_static",
                        widget=ComboWidget(_SCHEDULES),
                    ),
                    Input("context_stride", _INT, default=1, widget=NumberWidget(min=1)),
                    Input(
                        "closed_loop",
                        _BOOLEAN,
                        default=False,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    Input(
                        "fuse_method", _COMBO, default="pyramid", widget=ComboWidget(_FUSE_METHODS)
                    ),
                    Input("dim", _INT, default=0, widget=NumberWidget(min=0, max=5)),
                    Input(
                        "freenoise",
                        _BOOLEAN,
                        default=False,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    Input(
                        "cond_retain_index_list",
                        _STRING,
                        default="",
                        widget=StringWidget(multiline=False),
                    ),
                    Input(
                        "split_conds_to_windows",
                        _BOOLEAN,
                        default=False,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    Input(
                        "latent_retain_index_list",
                        _STRING,
                        default="",
                        widget=StringWidget(multiline=False),
                    ),
                    Input(
                        "causal_window_fix",
                        _BOOLEAN,
                        default=True,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    Output("MODEL", _MODEL),
                ),
            ),
            "ContextWindowsManual",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "ContextWindowsVisualizerKJ",
                    source_body=(
                        Input("model", _MODEL, required=False),
                        Input(
                            "frame_units",
                            _COMBO,
                            default="pixel",
                            widget=ComboWidget(("pixel", "latent")),
                        ),
                        Input("dim", _INT, default=2, widget=NumberWidget(min=0, max=5)),
                        Input(
                            "temporal_downscale",
                            _INT,
                            default=4,
                            widget=NumberWidget(min=1, max=16),
                        ),
                        Input(
                            "num_frames", _INT, default=161, widget=NumberWidget(min=1, max=100000)
                        ),
                        Input(
                            "context_length",
                            _INT,
                            default=81,
                            widget=NumberWidget(min=1, max=100000),
                        ),
                        Input(
                            "context_overlap",
                            _INT,
                            default=30,
                            widget=NumberWidget(min=0, max=100000),
                        ),
                        Input(
                            "context_schedule",
                            _COMBO,
                            default="standard_static",
                            widget=ComboWidget(
                                (*_SCHEDULES, "standard_static_balanced", "batched_shifted")
                            ),
                        ),
                        Input(
                            "context_stride", _INT, default=1, widget=NumberWidget(min=1, max=32)
                        ),
                        Input(
                            "closed_loop",
                            _BOOLEAN,
                            default=False,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Input(
                            "fuse_method",
                            _COMBO,
                            default="pyramid",
                            widget=ComboWidget((*_FUSE_METHODS, "hann", "gaussian")),
                        ),
                        Input(
                            "causal_window_fix",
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
                        Input("cond_retain_index_list", _STRING, default="", widget=StringWidget()),
                        Output("model", _MODEL),
                    ),
                    migration=ReplacementMigration(
                        (
                            "model",
                            "frame_units",
                            "dim",
                            "temporal_downscale",
                            "num_frames",
                            "context_length",
                            "context_overlap",
                            "context_schedule",
                            "context_stride",
                            "closed_loop",
                            "fuse_method",
                            "causal_window_fix",
                            "freenoise",
                            "cond_retain_index_list",
                        )
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("frame_units")
                                ),
                                ReplacementPredicate.value_equals("frame_units", units),
                            )
                            if units is not None
                            else None,
                            nodes={
                                **{
                                    name: ReplacementNode("dinkster.utilities.primitive_int")
                                    for name in ("length", "overlap", "downscale")
                                },
                                **{
                                    name: ReplacementNode("dinkster.utilities.math_expression")
                                    for name in ("length_math", "overlap_math")
                                },
                            }
                            if units == "pixel"
                            else {},
                            inputs={
                                **{
                                    name: MappingSource.copy(name)
                                    for name in (
                                        "model",
                                        "context_stride",
                                        "closed_loop",
                                        "dim",
                                        "freenoise",
                                        "cond_retain_index_list",
                                        "causal_window_fix",
                                    )
                                },
                                "context_schedule": MappingSource.from_value(
                                    "context_schedule",
                                    ValueTransform.enum_rename({name: name for name in _SCHEDULES}),
                                ),
                                "fuse_method": MappingSource.from_value(
                                    "fuse_method",
                                    ValueTransform.enum_rename(
                                        {name: name for name in _FUSE_METHODS}
                                    ),
                                ),
                                **(
                                    {
                                        "length:value": MappingSource.copy("context_length"),
                                        "overlap:value": MappingSource.copy("context_overlap"),
                                        "downscale:value": MappingSource.copy("temporal_downscale"),
                                        "length_math:expression": MappingSource.constant(
                                            "max((a - 1) // max(b, 1) + 1, 1)"
                                        ),
                                        "overlap_math:expression": MappingSource.constant(
                                            "max((a - 1) // max(b, 1) + 1, 0)"
                                        ),
                                    }
                                    if units == "pixel"
                                    else {
                                        "context_length": MappingSource.copy("context_length"),
                                        "context_overlap": MappingSource.copy("context_overlap"),
                                    }
                                ),
                            },
                            input_families={
                                f"{name}:values": InputFamilyMapping.from_members(
                                    InputFamilyMember.build("a", inputs={}),
                                    InputFamilyMember.build("b", inputs={}),
                                )
                                for name in ("length_math", "overlap_math")
                            }
                            if units == "pixel"
                            else {},
                            links=(
                                ReplacementLink("length:INT", "length_math:values.a"),
                                ReplacementLink("overlap:INT", "overlap_math:values.a"),
                                ReplacementLink("downscale:INT", "length_math:values.b"),
                                ReplacementLink("downscale:INT", "overlap_math:values.b"),
                                ReplacementLink("length_math:INT", "context_length"),
                                ReplacementLink("overlap_math:INT", "context_overlap"),
                            )
                            if units == "pixel"
                            else (),
                            outputs={"MODEL": "model"},
                            discard_inputs=("frame_units", "num_frames")
                            + (("temporal_downscale",) if units != "pixel" else ()),
                            warning=(
                                "Frame units could not be read; window length and overlap were "
                                "copied as written, check them. "
                                "The window visualization is not preserved."
                                if units is None
                                else "The window visualization is not preserved."
                            ),
                        )
                        for units in ("pixel", "latent", None)
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        context_length: int,
        context_overlap: int,
        context_schedule: str,
        context_stride: int,
        closed_loop: bool,
        fuse_method: str,
        dim: int,
        freenoise: bool,
        cond_retain_index_list: str = "",
        split_conds_to_windows: bool = False,
        latent_retain_index_list: str = "",
        causal_window_fix: bool = True,
        sequential_steps: int = 0,
        sequential_carry: int = 2,
    ) -> Mapping[str, object]:
        native = getattr(model, "with_native_context", None)
        if native is not None:
            if (
                dim != 2
                or split_conds_to_windows
                or cond_retain_index_list
                or latent_retain_index_list
            ):
                raise ValueError(
                    "Native temporal windows require dim 2 without "
                    "split conditioning or retained indices"
                )
            return cls.outputs(
                MODEL=native(
                    sequential_steps=sequential_steps,
                    sequential_carry=sequential_carry,
                    schedule=context_schedule,
                    freenoise=freenoise,
                    fuse_method=fuse_method,
                    context_length=context_length,
                    context_overlap=context_overlap,
                    context_stride=context_stride,
                    closed_loop=closed_loop,
                    causal_window_fix=causal_window_fix,
                )
            )
        context_windows = _context_windows()
        result = model.clone()
        result.model_options["context_handler"] = context_windows.IndexListContextHandler(
            context_schedule=context_windows.get_matching_context_schedule(context_schedule),
            fuse_method=context_windows.get_matching_fuse_method(fuse_method),
            context_length=context_length,
            context_overlap=context_overlap,
            context_stride=context_stride,
            closed_loop=closed_loop,
            dim=dim,
            freenoise=freenoise,
            cond_retain_index_list=cond_retain_index_list,
            split_conds_to_windows=split_conds_to_windows,
            latent_retain_index_list=latent_retain_index_list,
            causal_window_fix=causal_window_fix,
            sequential_steps=sequential_steps,
            sequential_carry=sequential_carry,
        )
        context_windows.create_prepare_sampling_wrapper(result)
        if freenoise or sequential_steps:
            context_windows.create_sampler_sample_wrapper(result)
        return cls.outputs(MODEL=result)
