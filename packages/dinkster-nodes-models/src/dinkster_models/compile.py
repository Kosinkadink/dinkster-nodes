"""Native Torch compilation and legacy Wan block-swap compatibility nodes."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_INT,
    BooleanWidget,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementRule,
    Section,
    TypeExpr,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL

_COMPILE_KEY = "torch.compile"


_COMPILE_KWARGS_KEY = "torch_compile_kwargs"


def _skip_transformer_options_guards(guard_entries: Any) -> list[bool]:
    return ["transformer_options" not in entry.name for entry in guard_entries]


def _apply_compiled_diffusion_model(compiled: Any) -> Callable[..., Any]:
    def wrapper(executor: Any, *args: Any, **kwargs: Any) -> Any:
        original = executor.class_obj.diffusion_model
        executor.class_obj.diffusion_model = compiled
        try:
            return executor(*args, **kwargs)
        finally:
            executor.class_obj.diffusion_model = original

    return wrapper


class TorchCompileModel(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.torch_compile_model",
                category="experimental",
                body=(
                    Input("model", _MODEL),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "backend",
                                TypeExpr.concrete(CORE_COMBO),
                                label="compilation method",
                                widget=ComboWidget(("inductor", "cudagraphs")),
                            ),
                        ),
                    ),
                    Output("MODEL", _MODEL),
                ),
                display_name="Torch Compile Model",
            ),
            "TorchCompileModel",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                *(
                    ReplacementRule(
                        source_type,
                        source_body=(
                            Input("model", _MODEL),
                            Input(
                                "backend",
                                TypeExpr.concrete(CORE_COMBO),
                                default="inductor",
                                widget=ComboWidget(("inductor", "cudagraphs")),
                            ),
                            Input(
                                "fullgraph",
                                TypeExpr.concrete(CORE_BOOLEAN),
                                default=False,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                            Input(
                                "mode",
                                TypeExpr.concrete(CORE_COMBO),
                                default="default",
                                widget=ComboWidget(
                                    (
                                        "default",
                                        "max-autotune",
                                        "max-autotune-no-cudagraphs",
                                        "reduce-overhead",
                                    )
                                ),
                            ),
                            *settings,
                            Output("MODEL", _MODEL),
                        ),
                        cases=(
                            ReplacementCase.build(
                                schema.node_type,
                                inputs={
                                    "model": MappingSource.link("model"),
                                    "backend": MappingSource.copy("backend"),
                                },
                                outputs={"MODEL": "MODEL"},
                                discard_inputs=(
                                    "fullgraph",
                                    "mode",
                                    *(row.id for row in settings),
                                ),
                                warning_inputs=(
                                    "fullgraph",
                                    "mode",
                                    *(row.id for row in settings),
                                ),
                                warning="Other compilation settings are not kept.",
                            ),
                        ),
                    )
                    for source_type, settings in (
                        (
                            "TorchCompileModelFluxAdvancedV2",
                            tuple(
                                Input(
                                    name,
                                    TypeExpr.concrete(CORE_BOOLEAN),
                                    default=default,
                                    widget=BooleanWidget(label_on="on", label_off="off"),
                                )
                                for name, default in (
                                    ("double_blocks", True),
                                    ("single_blocks", True),
                                    ("dynamic", False),
                                )
                            )
                            + (
                                Input(
                                    "dynamo_cache_size_limit",
                                    TypeExpr.concrete(CORE_INT),
                                    default=64,
                                    widget=NumberWidget(min=0, max=1024, step=1),
                                ),
                                Input(
                                    "force_parameter_static_shapes",
                                    TypeExpr.concrete(CORE_BOOLEAN),
                                    default=True,
                                    widget=BooleanWidget(label_on="on", label_off="off"),
                                ),
                            ),
                        ),
                        *(
                            (
                                source_type,
                                (
                                    Input(
                                        "dynamic",
                                        TypeExpr.concrete(CORE_COMBO),
                                        default="false",
                                        widget=ComboWidget(("auto", "true", "false")),
                                    )
                                    if source_type == "TorchCompileModelAdvanced"
                                    else Input(
                                        "dynamic",
                                        TypeExpr.concrete(CORE_BOOLEAN),
                                        default=False,
                                        widget=BooleanWidget(label_on="on", label_off="off"),
                                    ),
                                    Input(
                                        "compile_transformer_blocks_only",
                                        TypeExpr.concrete(CORE_BOOLEAN),
                                        default=True,
                                        widget=BooleanWidget(label_on="on", label_off="off"),
                                    ),
                                    Input(
                                        "dynamo_cache_size_limit",
                                        TypeExpr.concrete(CORE_INT),
                                        default=64,
                                        widget=NumberWidget(min=0, max=1024, step=1),
                                    ),
                                    *(
                                        (
                                            Input(
                                                "debug_compile_keys",
                                                TypeExpr.concrete(CORE_BOOLEAN),
                                                default=False,
                                                widget=BooleanWidget(
                                                    label_on="on", label_off="off"
                                                ),
                                            ),
                                            Input(
                                                "disable_dynamic_vram",
                                                TypeExpr.concrete(CORE_BOOLEAN),
                                                default=False,
                                                widget=BooleanWidget(
                                                    label_on="on", label_off="off"
                                                ),
                                            ),
                                        )
                                        if source_type == "TorchCompileModelAdvanced"
                                        else (
                                            Input(
                                                "force_parameter_static_shapes",
                                                TypeExpr.concrete(CORE_BOOLEAN),
                                                default=True,
                                                widget=BooleanWidget(
                                                    label_on="on", label_off="off"
                                                ),
                                            ),
                                        )
                                        if source_type == "TorchCompileModelWanVideoV2"
                                        else ()
                                    ),
                                ),
                            )
                            for source_type in (
                                "TorchCompileModelWanVideoV2",
                                "TorchCompileModelAdvanced",
                                "TorchCompileModelQwenImage",
                            )
                        ),
                    )
                ),
            ),
        )

    @classmethod
    def execute(cls, *, model: Any, backend: str) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        patcher_extension = importlib.import_module("dinkster_inference.patcher_extension")
        patched = model.clone(disable_dynamic=True)
        compile_kwargs = {
            "backend": backend,
            "options": {"guard_filter_fn": _skip_transformer_options_guards},
            "mode": None,
            "fullgraph": False,
            "dynamic": None,
        }
        compiled = torch.compile(patched.get_model_object("diffusion_model"), **compile_kwargs)
        patched.remove_wrappers_with_key(patcher_extension.WrappersMP.APPLY_MODEL, _COMPILE_KEY)
        patched.add_wrapper_with_key(
            patcher_extension.WrappersMP.APPLY_MODEL,
            _COMPILE_KEY,
            _apply_compiled_diffusion_model(compiled),
        )
        patched.model_options[_COMPILE_KWARGS_KEY] = compile_kwargs
        return cls.outputs(MODEL=patched)
