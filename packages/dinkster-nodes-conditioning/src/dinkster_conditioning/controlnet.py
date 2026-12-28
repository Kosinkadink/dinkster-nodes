"""Native ControlNet conditioning and union-type selection."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_FLOAT,
    MASK_TYPE,
    ComboOption,
    ComboWidget,
    Group,
    Input,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    Record,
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
from dinkster_pack_helpers.batch_resize import match_batch_counts
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import CONTROL_NET as _CONTROL_NET
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import VAE as _VAE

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
                    Input("image", _IMAGE, required=False),
                    _strength(),
                    *_range(),
                    Input("vae", _VAE, required=False),
                    Input(
                        "source_mask",
                        TypeExpr.concrete(MASK_TYPE),
                        required=False,
                        tooltip=(
                            "Checkpoint source channels, not an effect mask. "
                            "Used by Qwen DiffSynth and Z-Image inpaint checkpoints."
                        ),
                    ),
                    Input("inpaint_image", _IMAGE, required=False),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Group(
                                "keyframes",
                                keys=Numbered("keyframe_", start=0),
                                grows="button",
                                min_members=0,
                                reorderable=True,
                                tooltip=(
                                    "Stepwise schedule. Empty keeps fixed strength; "
                                    "starts include their exact boundary."
                                ),
                                member=(
                                    _range()[0],
                                    _strength(),
                                    Input(
                                        "inherit_missing",
                                        TypeExpr.concrete(CORE_BOOLEAN),
                                        default=True,
                                    ),
                                    *(
                                        Input(
                                            stream,
                                            TypeExpr.list_of(TypeExpr.concrete(CORE_FLOAT)),
                                            required=False,
                                            tooltip=(
                                                "Weights in emitted stream order. "
                                                "Qwen uses input blocks in forward order."
                                            ),
                                        )
                                        for stream in ("input", "middle", "output")
                                    ),
                                ),
                            ),
                        ),
                    ),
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
        image: object | None = None,
        strength: float = 1.0,
        start_percent: float = 0.0,
        end_percent: float = 1.0,
        vae: Any = None,
        extra_concat: list[Any] | None = None,
        source_mask: object | None = None,
        inpaint_image: object | None = None,
        keyframes: Members[Record] = Members[Record](),
    ) -> Mapping[str, object]:
        if strength == 0:
            return cls.outputs(positive=positive, negative=negative)
        if image is None and inpaint_image is None:
            raise ValueError("Apply ControlNet requires a guide image or a supported inpaint image")
        hint: Any = None if image is None else materialize_image(image).movedim(-1, 1)
        inpaint: Any = (
            None if inpaint_image is None else materialize_image(inpaint_image).movedim(-1, 1)
        )
        schedule = None
        if keyframes:
            controlnet = importlib.import_module("dinkster_inference.controlnet")
            schedule = [
                controlnet.ControlKeyframe(
                    frame["start_percent"],
                    frame["strength"],
                    {
                        stream: tuple(cast(Sequence[float], frame[stream]))
                        for stream in ("input", "middle", "output")
                        if frame.get(stream)
                    },
                    frame.get("inherit_missing", True),
                )
                for frame in keyframes
            ]
        controls: dict[Any, Any] = {}
        outputs: list[list[list[Any]]] = []
        for conditioning in (positive, negative):
            result: list[list[Any]] = []
            for text, metadata in conditioning:
                previous = metadata.get("control")
                if previous in controls:
                    control = controls[previous]
                else:
                    control = control_net.copy()
                    if inpaint is not None:
                        setter = getattr(control, "set_inpaint_image", None)
                        if setter is None:
                            raise ValueError("This ControlNet does not accept inpaint images")
                        setter(inpaint)
                    control.set_cond_hint(
                        hint,
                        strength,
                        (start_percent, end_percent),
                        vae=vae,
                        extra_concat=[] if extra_concat is None else extra_concat,
                    )
                    if source_mask is not None:
                        setter = getattr(control, "set_source_mask", None)
                        if setter is None:
                            raise ValueError(
                                "This ControlNet does not accept checkpoint source masks"
                            )
                        setter(materialize_image(source_mask))
                    if schedule is not None:
                        control.set_keyframes(schedule)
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
                            when=ReplacementPredicate.input_connected("type") if wired else None,
                            warning="The type could not be read from its wire; "
                            "the saved type was used."
                            if wired
                            else "",
                        )
                        for wired in (True, False)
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
            image_value, mask_value = match_batch_counts([image_value, mask_value])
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
