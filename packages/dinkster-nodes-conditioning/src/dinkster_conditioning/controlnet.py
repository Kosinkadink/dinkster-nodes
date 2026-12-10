"""Native ControlNet conditioning and union-type selection."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CONTROL_NET_TYPE,
    CORE_COMBO,
    CORE_FLOAT,
    IMAGE_TYPE,
    MASK_TYPE,
    VAE_TYPE,
    ComboOption,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeExpr,
    ValueTransform,
    materialize_image,
    with_identity_replacement,
)

_CONDITIONING = TypeExpr.concrete(CONDITIONING_TYPE)


_CONTROL_NET = TypeExpr.concrete(CONTROL_NET_TYPE)


_IMAGE = TypeExpr.concrete(IMAGE_TYPE)


_VAE = TypeExpr.concrete(VAE_TYPE)


_CATEGORY = "model/conditioning/controlnet"


_UNION_CONTROLNET_TYPES = {
    "openpose": 0,
    "depth": 1,
    "hed/pidi/scribble/ted": 2,
    "canny/lineart/anime_lineart/mlsd": 3,
    "normal": 4,
    "segment": 5,
    "tile": 6,
    "repaint": 7,
}


def _strength() -> Input:
    return Input(
        "strength",
        TypeExpr.concrete(CORE_FLOAT),
        default=1.0,
        widget=NumberWidget(min=0.0, max=10.0, step=0.01),
    )


def _range() -> tuple[Input, ...]:
    return tuple(
        Input(
            name,
            TypeExpr.concrete(CORE_FLOAT),
            default=default,
            widget=NumberWidget(min=0.0, max=1.0, step=0.001),
        )
        for name, default in (("start_percent", 0.0), ("end_percent", 1.0))
    )


class ControlNetApplyAdvanced(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.conditioning.control_net_apply_advanced",
                display_name="Apply ControlNet",
                category=_CATEGORY,
                search_terms=("controlnet", "apply controlnet", "use controlnet", "control net"),
                body=(
                    Input("positive", _CONDITIONING),
                    Input("negative", _CONDITIONING),
                    Input("control_net", _CONTROL_NET),
                    Input("image", _IMAGE),
                    _strength(),
                    *_range(),
                    Input("vae", _VAE, required=False),
                    Output("positive", _CONDITIONING),
                    Output("negative", _CONDITIONING),
                ),
            ),
            "ControlNetApplyAdvanced",
        )
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    from_type="ControlNetApplySD3",
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={port.id: MappingSource.copy(port.id) for port in schema.inputs},
                            outputs={"positive": "positive", "negative": "negative"},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        control_net: Any,
        image: object,
        strength: float = 1.0,
        start_percent: float = 0.0,
        end_percent: float = 1.0,
        vae: Any = None,
        extra_concat: list[Any] | None = None,
    ) -> Mapping[str, object]:
        if strength == 0:
            return cls.outputs(positive=positive, negative=negative)
        hint: Any = materialize_image(image)
        hint = hint.movedim(-1, 1)
        controls: dict[Any, Any] = {}
        outputs: list[list[list[Any]]] = []
        for conditioning in (positive, negative):
            result: list[list[Any]] = []
            for text, metadata in conditioning:
                previous = metadata.get("control")
                if previous in controls:
                    control = controls[previous]
                else:
                    control = control_net.copy().set_cond_hint(
                        hint,
                        strength,
                        (start_percent, end_percent),
                        vae=vae,
                        extra_concat=[] if extra_concat is None else extra_concat,
                    )
                    control.set_previous_controlnet(previous)
                    controls[previous] = control
                result.append(
                    [text, {**metadata, "control": control, "control_apply_to_uncond": False}]
                )
            outputs.append(result)
        return cls.outputs(positive=outputs[0], negative=outputs[1])


class SetUnionControlNetType(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = with_identity_replacement(
            NodeSchema(
                node_type="dinkster.conditioning.set_union_control_net_type",
                display_name="Set Union ControlNet Type",
                category=_CATEGORY,
                search_terms=("set controlnet type", "union controlnet type"),
                body=(
                    Input("control_net", _CONTROL_NET),
                    Input(
                        "type",
                        TypeExpr.concrete(CORE_COMBO),
                        widget=ComboWidget(
                            tuple(ComboOption(name) for name in ("auto", *_UNION_CONTROLNET_TYPES))
                        ),
                    ),
                    Output("CONTROL_NET", _CONTROL_NET),
                ),
            ),
            "SetUnionControlNetType",
        )
        types = {
            "auto": "auto",
            "canny": "openpose",
            "tile": "depth",
            "depth": "hed/pidi/scribble/ted",
            "blur": "canny/lineart/anime_lineart/mlsd",
            "pose": "normal",
            "gray": "segment",
            "low quality": "tile",
        }
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                ReplacementRule(
                    "SetShakkerLabsUnionControlNetType",
                    migration=ReplacementMigration(("control_net", "type")),
                    source_body=(
                        Input("control_net", _CONTROL_NET),
                        Input(
                            "type",
                            TypeExpr.concrete(CORE_COMBO),
                            default="auto",
                            widget=ComboWidget(tuple(types)),
                        ),
                        Output("CONTROL_NET", _CONTROL_NET),
                    ),
                    cases=tuple(
                        ReplacementCase.build(
                            schema.node_type,
                            inputs={
                                "control_net": MappingSource.copy("control_net"),
                                "type": MappingSource.from_value(
                                    "type", ValueTransform.enum_rename(types)
                                ),
                            },
                            outputs={"CONTROL_NET": "CONTROL_NET"},
                            when=ReplacementPredicate.all_of(
                                ReplacementPredicate.input_connected("type")
                                if wired
                                else ReplacementPredicate.not_(
                                    ReplacementPredicate.input_connected("type")
                                ),
                                ReplacementPredicate.not_(
                                    ReplacementPredicate.value_equals("type", "auto")
                                )
                                if renamed
                                else ReplacementPredicate.value_equals("type", "auto"),
                            )
                            if wired or renamed
                            else None,
                            warning=" ".join(
                                text
                                for text in (
                                    "The control type keeps its number, but its displayed name "
                                    "describes a different kind of control."
                                    if renamed
                                    else "",
                                    "The type could not be read from its wire; "
                                    "the saved type was used."
                                    if wired
                                    else "",
                                )
                                if text
                            ),
                        )
                        for wired in (True, False)
                        for renamed in (True, False)
                    ),
                ),
            ),
        )

    @classmethod
    def execute(cls, *, control_net: Any, type: str) -> Mapping[str, object]:
        result = control_net.copy()
        number = _UNION_CONTROLNET_TYPES.get(type, -1)
        result.set_extra_arg("control_type", [number] if number >= 0 else [])
        return cls.outputs(CONTROL_NET=result)


class ControlNetInpaintingAliMamaApply(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.conditioning.control_net_inpainting_ali_mama_apply",
                display_name="Apply ControlNet Inpainting (AliMama)",
                category=_CATEGORY,
                search_terms=("masked controlnet",),
                body=(
                    Input("positive", _CONDITIONING),
                    Input("negative", _CONDITIONING),
                    Input("control_net", _CONTROL_NET),
                    Input("vae", _VAE),
                    Input("image", _IMAGE),
                    Input("mask", TypeExpr.concrete(MASK_TYPE)),
                    _strength(),
                    Section("advanced", label="Advanced", collapsed=True, rows=(*_range(),)),
                    Output("positive", _CONDITIONING),
                    Output("negative", _CONDITIONING),
                ),
            ),
            "ControlNetInpaintingAliMamaApply",
        )

    @classmethod
    def execute(
        cls,
        *,
        positive: Sequence[Sequence[Any]],
        negative: Sequence[Sequence[Any]],
        control_net: Any,
        vae: Any,
        image: object,
        mask: object,
        strength: float = 1.0,
        start_percent: float = 0.0,
        end_percent: float = 1.0,
    ) -> Mapping[str, object]:
        extra_concat: list[Any] = []
        image_value: Any = materialize_image(image)
        if control_net.concat_mask:
            utils = importlib.import_module("dinkster_inference.utils")
            mask_value: Any = materialize_image(mask)
            inverse_mask = 1.0 - mask_value.reshape(
                (-1, 1, mask_value.shape[-2], mask_value.shape[-1])
            )
            mask_apply = utils.common_upscale(
                inverse_mask, image_value.shape[2], image_value.shape[1], "bilinear", "center"
            ).round()
            image_value = image_value * mask_apply.movedim(1, -1).repeat(
                1, 1, 1, image_value.shape[3]
            )
            extra_concat = [inverse_mask]
        return ControlNetApplyAdvanced.execute(
            positive=positive,
            negative=negative,
            control_net=control_net,
            image=image_value,
            strength=strength,
            start_percent=start_percent,
            end_percent=end_percent,
            vae=vae,
            extra_concat=extra_concat,
        )
