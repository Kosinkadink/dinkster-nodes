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
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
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


def _combine_schema(node_type: str, count: int) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=f"Combine Hooks [{count}]",
        category="advanced/hooks/combine",
        search_terms=("merge hooks",) if count == 2 else (),
        body=(
            *tuple(
                Input(f"hooks_{letter}", _HOOKS, required=False) for letter in "ABCDEFGH"[:count]
            ),
            Output("HOOKS", _HOOKS),
        ),
    )


class CombineHooks2(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _combine_schema("dinkster.models.combine_hooks2", 2), "CombineHooks2"
        )

    @classmethod
    def execute(
        cls, *, hooks_A: Any | None = None, hooks_B: Any | None = None
    ) -> Mapping[str, object]:
        candidates = [hooks_A, hooks_B]
        result = _hooks().HookGroup.combine_all_hooks(candidates)
        return cls.outputs(HOOKS=retain_hook_weights(result, *candidates))


class CombineHooks4(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _combine_schema("dinkster.models.combine_hooks4", 4), "CombineHooks4"
        )

    @classmethod
    def execute(cls, **inputs: Any) -> Mapping[str, object]:
        candidates = [inputs.get(f"hooks_{letter}") for letter in "ABCD"]
        result = _hooks().HookGroup.combine_all_hooks(candidates)
        return cls.outputs(HOOKS=retain_hook_weights(result, *candidates))


class CombineHooks8(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _combine_schema("dinkster.models.combine_hooks8", 8), "CombineHooks8"
        )

    @classmethod
    def execute(cls, **inputs: Any) -> Mapping[str, object]:
        candidates = [inputs.get(f"hooks_{letter}") for letter in "ABCDEFGH"]
        result = _hooks().HookGroup.combine_all_hooks(candidates)
        return cls.outputs(HOOKS=retain_hook_weights(result, *candidates))
