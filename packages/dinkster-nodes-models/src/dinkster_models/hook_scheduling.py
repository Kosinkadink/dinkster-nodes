"""Native scheduling and composition for inference hook groups."""

from __future__ import annotations

import importlib
import logging
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CURVE_TYPE,
    BooleanWidget,
    ComboOption,
    ComboWidget,
    Curve,
    CurveWidget,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    Item,
    MappingSource,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    ReplacementCase,
    ReplacementMigration,
    ReplacementRule,
    Section,
    TypeExpr,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import HOOK_KEYFRAMES as _HOOK_KEYFRAMES
from dinkster_pack_helpers.declaration_types import HOOKS as _HOOKS
from dinkster_pack_helpers.declaration_types import INT as _INT

_CATEGORY = "advanced/hooks/scheduling"


def _hooks() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.hooks")


def retain_hook_weights(result: Any, *sources: Any) -> Any:
    if result is None or any(result is source for source in sources):
        return result
    retained: list[object] = []
    for source in (result, *sources):
        if source is None or not any(
            hook == cloned
            and all(
                getattr(hook, field, None) is getattr(cloned, field, None)
                for field in ("weights", "weights_clip")
            )
            for hook in source.hooks
            for cloned in result.hooks
        ):
            continue
        derived = getattr(source, "_dinkster_hook_keyframe_refs", ())
        for owner in getattr(source, "_dinkster_resident_refs", ()):
            # Only explicit owners survive cloning; normalization derives the new schedule.
            if not any(owner is old for old in (*derived, *retained)):
                retained.append(owner)
    result._dinkster_resident_refs = tuple(retained)
    return result


def _keyframes(previous: Any | None) -> Any:
    hooks = _hooks()
    return hooks.HookKeyframeGroup() if previous is None else previous.clone()


def _append_keyframes(
    previous: Any | None,
    strengths: Any,
    start_percent: float,
    end_percent: float,
    *,
    print_keyframes: bool,
) -> Any:
    hooks = _hooks()
    result = _keyframes(previous)
    values = (float(strengths),) if type(strengths) in (int, float) else tuple(strengths)
    percents = hooks.InterpolationMethod.get_weights(
        num_from=start_percent,
        num_to=end_percent,
        length=len(values),
        method=hooks.InterpolationMethod.LINEAR,
    )
    for index, (percent, strength) in enumerate(zip(percents, values, strict=True)):
        result.add(
            hooks.HookKeyframe(
                strength=strength,
                start_percent=percent,
                guarantee_steps=1 if index == 0 else 0,
            )
        )
        if print_keyframes:
            logging.info("Hook Keyframe - start_percent:%s = %s", percent, strength)
    return result


class HookKeyframesFromCurve(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            node_type="dinkster.models.hook_keyframes_from_curve",
            display_name="Hook Keyframes from Curve",
            category=_CATEGORY,
            body=(
                Input(
                    "curve",
                    TypeExpr.concrete(CURVE_TYPE),
                    default={"points": [[0.0, 1.0], [1.0, 1.0]], "interpolation": "step"},
                    widget=CurveWidget(interpolations=("step",)),
                ),
                Input("prev_hook_kf", _HOOK_KEYFRAMES, required=False),
                Output("HOOK_KF", _HOOK_KEYFRAMES),
            ),
        )

    @classmethod
    def execute(cls, *, curve: Curve, prev_hook_kf: Any | None = None) -> Mapping[str, object]:
        hooks = _hooks()
        result = _keyframes(prev_hook_kf)
        for index, (position, strength) in enumerate(curve.points):
            result.add(
                hooks.HookKeyframe(
                    strength=strength,
                    start_percent=position,
                    guarantee_steps=1 if index == 0 else 0,
                )
            )
        return cls.outputs(HOOK_KF=result)


class SetHookKeyframes(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.set_hook_keyframes",
                display_name="Set Hook Keyframes",
                category=_CATEGORY,
                body=(
                    Input("hooks", _HOOKS),
                    Input("hook_kf", _HOOK_KEYFRAMES, required=False),
                    Output("HOOKS", _HOOKS),
                ),
            ),
            "SetHookKeyframes",
        )

    @classmethod
    def execute(cls, *, hooks: Any, hook_kf: Any | None = None) -> Mapping[str, object]:
        if hook_kf is None:
            return cls.outputs(HOOKS=hooks)
        result = hooks.clone()
        result.set_keyframes_on_hooks(hook_kf)
        return cls.outputs(HOOKS=retain_hook_weights(result, hooks))


class CreateHookKeyframe(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.create_hook_keyframe",
                display_name="Create Hook Keyframe",
                category=_CATEGORY,
                search_terms=("hook scheduling", "strength animation", "timed hook"),
                body=(
                    Input(
                        "strength_mult",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=-20.0, max=20.0, step=0.01),
                    ),
                    Input(
                        "start_percent",
                        _FLOAT,
                        default=0.0,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                    ),
                    Input("prev_hook_kf", _HOOK_KEYFRAMES, required=False),
                    Output("HOOK_KF", _HOOK_KEYFRAMES),
                ),
            ),
            "CreateHookKeyframe",
        )

    @classmethod
    def execute(
        cls, *, strength_mult: float, start_percent: float, prev_hook_kf: Any | None = None
    ) -> Mapping[str, object]:
        result = _keyframes(prev_hook_kf)
        result.add(_hooks().HookKeyframe(strength=strength_mult, start_percent=start_percent))
        return cls.outputs(HOOK_KF=result)


class CreateHookKeyframesInterpolated(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        interpolation = ("linear", "ease_in", "ease_out", "ease_in_out")
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.create_hook_keyframes_interpolated",
                display_name="Create Hook Keyframes Interpolated",
                category=_CATEGORY,
                search_terms=(
                    *(
                        "ease hook strength",
                        "smooth hook transition",
                        "interpolate keyframes",
                    ),
                    "Create Hook Keyframes Interp.",
                ),
                body=(
                    Input(
                        "strength_start",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=0.0, max=10.0, step=0.001),
                    ),
                    Input(
                        "strength_end",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=0.0, max=10.0, step=0.001),
                    ),
                    Input(
                        "interpolation",
                        _COMBO,
                        widget=ComboWidget(tuple(ComboOption(value) for value in interpolation)),
                    ),
                    Input(
                        "start_percent",
                        _FLOAT,
                        default=0.0,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                    ),
                    Input(
                        "end_percent",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                    ),
                    Input(
                        "keyframes_count",
                        _INT,
                        default=5,
                        widget=NumberWidget(min=2, max=100, step=1),
                    ),
                    Input("prev_hook_kf", _HOOK_KEYFRAMES, required=False),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "print_keyframes",
                                _BOOLEAN,
                                default=False,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                    Output("HOOK_KF", _HOOK_KEYFRAMES),
                ),
            ),
            "CreateHookKeyframesInterpolated",
        )

    @classmethod
    def execute(
        cls,
        *,
        strength_start: float,
        strength_end: float,
        interpolation: str,
        start_percent: float,
        end_percent: float,
        keyframes_count: int,
        print_keyframes: bool = False,
        prev_hook_kf: Any | None = None,
    ) -> Mapping[str, object]:
        hooks = _hooks()
        result = _keyframes(prev_hook_kf)
        percents = hooks.InterpolationMethod.get_weights(
            start_percent, end_percent, keyframes_count, hooks.InterpolationMethod.LINEAR
        )
        strengths = hooks.InterpolationMethod.get_weights(
            strength_start, strength_end, keyframes_count, interpolation
        )
        for index, (percent, strength) in enumerate(zip(percents, strengths, strict=True)):
            result.add(
                hooks.HookKeyframe(
                    strength=strength,
                    start_percent=percent,
                    guarantee_steps=1 if index == 0 else 0,
                )
            )
            if print_keyframes:
                logging.info("Hook Keyframe - start_percent:%s = %s", percent, strength)
        return cls.outputs(HOOK_KF=result)


class CreateHookKeyframesFromFloats(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.create_hook_keyframes_from_floats",
                display_name="Create Hook Keyframes from Floats",
                category=_CATEGORY,
                search_terms=("batch keyframes", "strength list to keyframes"),
                body=(
                    Input(
                        "floats_strength",
                        _FLOAT,
                        default=-1,
                        pin_first=True,
                        accepts_list=True,
                        widget=NumberWidget(min=-1, step=0.001),
                    ),
                    Input(
                        "start_percent",
                        _FLOAT,
                        default=0.0,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                    ),
                    Input(
                        "end_percent",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                    ),
                    Input("prev_hook_kf", _HOOK_KEYFRAMES, required=False),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "print_keyframes",
                                _BOOLEAN,
                                default=False,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                    Output("HOOK_KF", _HOOK_KEYFRAMES),
                ),
            ),
            "CreateHookKeyframesFromFloats",
        )

    @classmethod
    def execute(
        cls,
        *,
        floats_strength: object,
        start_percent: float,
        end_percent: float,
        print_keyframes: bool = False,
        prev_hook_kf: Any | None = None,
    ) -> Mapping[str, object]:
        result = _append_keyframes(
            prev_hook_kf,
            floats_strength,
            start_percent,
            end_percent,
            print_keyframes=print_keyframes,
        )
        return cls.outputs(HOOK_KF=result)


class CombineHooks(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        node_type = "dinkster.models.combine_hooks"
        rules: list[ReplacementRule] = []
        for count in (2, 4, 8):
            names = tuple(f"hooks_{letter}" for letter in "ABCDEFGH"[:count])
            source_body = (
                *(Input(name, _HOOKS, required=False) for name in names),
                Output("HOOKS", _HOOKS),
            )
            case = ReplacementCase.build(
                node_type,
                input_families={
                    "hooks": InputFamilyMapping.from_members(
                        *(
                            InputFamilyMember.build(
                                str(index), inputs={"hook": MappingSource.copy(name)}
                            )
                            for index, name in enumerate(names, start=1)
                        )
                    )
                },
                outputs={"HOOKS": "HOOKS"},
            )
            for source in (f"CombineHooks{count}", f"dinkster.models.combine_hooks{count}"):
                rules.append(
                    ReplacementRule(
                        source,
                        migration=ReplacementMigration(names),
                        source_body=source_body,
                        cases=(case,),
                        preset_name=f"Combine Hooks [{count}]"
                        if source.startswith("dinkster.")
                        else "",
                        preset_category="advanced/hooks/combine",
                        preset_search_terms=(f"CombineHooks{count}",),
                    )
                )
        return NodeSchema(
            node_type=node_type,
            display_name="Combine Hooks",
            category="advanced/hooks/combine",
            search_terms=("merge hooks",),
            body=(
                Output("HOOKS", _HOOKS, own_row=True),
                Group(
                    "hooks",
                    value=Input("hook", _HOOKS, required=False),
                    keys=Numbered("", start=1),
                    grows="button",
                    min_members=2,
                    reorderable=True,
                    add_label="Add hook",
                    open_name=False,
                ),
            ),
            replacements=tuple(rules),
        )

    @classmethod
    def execute(cls, *, hooks: Members[Item]) -> Mapping[str, object]:
        candidates = [member.value for member in hooks]
        result = _hooks().HookGroup.combine_all_hooks(candidates)
        return cls.outputs(HOOKS=retain_hook_weights(result, *candidates))
