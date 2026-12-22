"""Native conditioning and CLIP hook nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    BooleanWidget,
    ComboWidget,
    Formula,
    Group,
    Input,
    InputFamilyMapping,
    InputFamilyMember,
    MappingSource,
    Members,
    Named,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    Record,
    ReplacementCase,
    ReplacementLink,
    ReplacementMigration,
    ReplacementNode,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import CLIP as _CLIP
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import HOOKS as _HOOKS
from dinkster_pack_helpers.declaration_types import MASK as _MASK
from dinkster_pack_helpers.declaration_types import TIMESTEPS_RANGE as _TIMESTEPS_RANGE

from .hook_scheduling import retain_hook_weights

_CATEGORY = "advanced/hooks"


def _hooks() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.hooks")


def _properties_inputs() -> tuple[Input, ...]:
    return (
        Input(
            "strength",
            _FLOAT,
            default=1.0,
            widget=NumberWidget(min=0.0, max=10.0, step=0.01),
        ),
        Input(
            "set_cond_area",
            _COMBO,
            default="default",
            widget=ComboWidget(("default", "mask bounds")),
        ),
        Input("mask", _MASK, required=False),
        Input("hooks", _HOOKS, required=False),
        Input("timesteps", _TIMESTEPS_RANGE, required=False),
    )


def _retain_conditioning_weights(
    results: list[list[Any]], originals: Sequence[Sequence[Any]], hooks: object | None
) -> list[list[Any]]:
    if hooks is not None:
        for result, original in zip(results, originals, strict=True):
            for (_, metadata), (_, previous) in zip(result, original, strict=True):
                retain_hook_weights(metadata.get("hooks"), previous.get("hooks"), hooks)
    return results


def _branch_schema(
    operation: str,
    title: str,
    source: str,
    short_name: str,
    *,
    combine: bool,
    fallback: bool = False,
) -> NodeSchema:
    target = f"dinkster.models.conditioning_branches_{operation}"
    shared = (Input("hooks", _HOOKS, required=False),) if fallback else _properties_inputs()
    added = "DEFAULT" if fallback else "NEW"
    rules: list[ReplacementRule] = []
    for pair in (False, True):
        sides = ("positive", "negative") if pair else ("cond",)
        outputs = sides if pair else ("conditioning",)
        old_inputs: list[str] = list(sides) if combine else []
        old_inputs.extend(f"{side}_{added}" for side in sides)
        body = (
            *(Input(name, _CONDITIONING) for name in old_inputs),
            *shared,
            *(Output(name, _CONDITIONING) for name in outputs),
        )
        case = ReplacementCase.build(
            target,
            inputs={spec.id: MappingSource.copy(spec.id) for spec in shared},
            input_families={
                "branches": InputFamilyMapping.from_members(
                    *(
                        InputFamilyMember.build(
                            side,
                            inputs={
                                **({"existing": MappingSource.copy(side)} if combine else {}),
                                "added": MappingSource.copy(f"{side}_{added}"),
                            },
                        )
                        for side in sides
                    )
                )
            },
            outputs={
                f"branches.{side}.conditioning": name
                for side, name in zip(sides, outputs, strict=True)
            },
        )
        foreign = ("Pair" if pair else "") + source
        native = f"dinkster.models.{'pair_' if pair else ''}conditioning_{operation}"
        role = "Pair " if pair else ""
        rules.extend(
            (
                ReplacementRule(foreign, cases=(case,), source_body=body),
                ReplacementRule(
                    native,
                    cases=(case,),
                    source_body=body,
                    preset_name=f"Conditioning {role}{title}",
                    preset_category=f"{_CATEGORY}/cond {'pair' if pair else 'single'}",
                    preset_search_terms=(foreign, f"Cond {role}{short_name}"),
                ),
            )
        )
    return NodeSchema(
        node_type=target,
        display_name=f"Conditioning Branches {title}",
        category=f"{_CATEGORY}/conditioning",
        body=(
            Group(
                "branches",
                keys=Named(
                    ("cond", "positive", "negative", *(f"branch_{i}" for i in range(4, 513)))
                ),
                grows="button",
                min_members=1,
                reorderable=True,
                add_label="Add branch",
                open_name=False,
                member_label=Formula(
                    '"Positive" if key() == "positive" else "Negative" if key() == "negative" '
                    'else "Branch " + str(index() + 1)'
                ),
                member=(
                    *((Input("existing", _CONDITIONING),) if combine else ()),
                    Input("added", _CONDITIONING, label="Default" if fallback else "New"),
                    Output("conditioning", _CONDITIONING),
                ),
            ),
            *shared,
        ),
        replacements=tuple(rules),
    )


def _packets(branches: Members[Record], field: str) -> list[Sequence[Any]]:
    return [cast(Sequence[Any], branch[field]) for branch in branches]


def _branch_outputs(
    branches: Members[Record], results: list[list[Any]], hooks: object | None
) -> Mapping[str, object]:
    originals = [
        [*cast(Sequence[Any], branch.get("existing", ())), *cast(Sequence[Any], branch["added"])]
        for branch in branches
    ]
    retained = _retain_conditioning_weights(results, originals, hooks)
    return {
        "branches": {
            branch.key: {"conditioning": result}
            for branch, result in zip(branches, retained, strict=True)
        }
    }


class ConditioningSetProperties(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = _branch_schema(
            "set_properties",
            "Set Properties",
            "ConditioningSetProperties",
            "Set Props",
            combine=False,
        )
        combine = "dinkster.models.conditioning_branches_set_properties_and_combine"
        return replace(
            schema,
            replacements=(
                *schema.replacements,
                *(
                    ReplacementRule(
                        "ConditioningSetMaskAndCombine" + (str(count) if count > 2 else ""),
                        migration=ReplacementMigration(
                            (*(f"mask_{i}_strength" for i in range(1, count + 1)), "set_cond_area")
                        ),
                        source_body=(
                            *(
                                Input(f"{side}_{i}", _CONDITIONING)
                                for i in range(1, count + 1)
                                for side in ("positive", "negative")
                            ),
                            *(Input(f"mask_{i}", _MASK) for i in range(1, count + 1)),
                            *(
                                Input(
                                    f"mask_{i}_strength",
                                    _FLOAT,
                                    default=1.0,
                                    widget=NumberWidget(min=0.0, max=10.0, step=0.01),
                                )
                                for i in range(1, count + 1)
                            ),
                            Input(
                                "set_cond_area",
                                _COMBO,
                                default="default",
                                widget=ComboWidget(("default", "mask bounds")),
                            ),
                            Output("combined_positive", _CONDITIONING),
                            Output("combined_negative", _CONDITIONING),
                        ),
                        cases=tuple(
                            ReplacementCase.build(
                                combine,
                                when=(
                                    ReplacementPredicate.all_of(
                                        ReplacementPredicate.not_(
                                            ReplacementPredicate.input_connected("set_cond_area")
                                        ),
                                        ReplacementPredicate.value_equals("set_cond_area", area),
                                    )
                                    if area is not None
                                    else None
                                ),
                                nodes={
                                    f"pair{i}": ReplacementNode(
                                        schema.node_type if i == 1 else combine
                                    )
                                    for i in range(1, count)
                                },
                                inputs={
                                    f"{prefix}{field}": mapping
                                    for i in range(1, count + 1)
                                    for prefix in (f"pair{i}:" if i < count else "",)
                                    for field, mapping in (
                                        ("mask", MappingSource.copy(f"mask_{i}")),
                                        ("strength", MappingSource.copy(f"mask_{i}_strength")),
                                        (
                                            "set_cond_area",
                                            MappingSource.constant(area or "default"),
                                        ),
                                    )
                                },
                                input_families={
                                    f"{prefix}branches": InputFamilyMapping.from_members(
                                        *(
                                            InputFamilyMember.build(
                                                side,
                                                inputs={"added": MappingSource.copy(f"{side}_{i}")},
                                            )
                                            for side in ("positive", "negative")
                                        )
                                    )
                                    for i in range(1, count + 1)
                                    for prefix in (f"pair{i}:" if i < count else "",)
                                },
                                links=tuple(
                                    ReplacementLink(
                                        f"pair{i}:branches.{side}.conditioning",
                                        f"{prefix}branches.{side}.existing",
                                    )
                                    for i in range(1, count)
                                    for side in ("positive", "negative")
                                    for prefix in (f"pair{i + 1}:" if i + 1 < count else "",)
                                ),
                                outputs={
                                    f"branches.{side}.conditioning": f"combined_{side}"
                                    for side in ("positive", "negative")
                                },
                                warning=(
                                    "The area choice could not be read; default was used."
                                    if area is None
                                    else ""
                                ),
                            )
                            for area in ("default", "mask bounds", None)
                        ),
                    )
                    for count in range(2, 6)
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        branches: Members[Record],
        strength: float = 1.0,
        set_cond_area: str = "default",
        mask: object | None = None,
        hooks: object | None = None,
        timesteps: tuple[float, float] | None = None,
    ) -> Mapping[str, object]:
        results = _hooks().set_conds_props(
            _packets(branches, "added"),
            strength,
            set_cond_area,
            mask=None if mask is None else materialize_image(mask),
            hooks=hooks,
            timesteps_range=timesteps,
        )
        return _branch_outputs(branches, results, hooks)


class ConditioningSetPropertiesAndCombine(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _branch_schema(
            "set_properties_and_combine",
            "Set Properties Combine",
            "ConditioningSetPropertiesAndCombine",
            "Set Props Combine",
            combine=True,
        )

    @classmethod
    def execute(
        cls,
        *,
        branches: Members[Record],
        strength: float = 1.0,
        set_cond_area: str = "default",
        mask: object | None = None,
        hooks: object | None = None,
        timesteps: tuple[float, float] | None = None,
    ) -> Mapping[str, object]:
        result = _hooks().set_conds_props_and_combine(
            _packets(branches, "existing"),
            _packets(branches, "added"),
            strength,
            set_cond_area,
            mask=None if mask is None else materialize_image(mask),
            hooks=hooks,
            timesteps_range=timesteps,
        )
        return _branch_outputs(branches, result, hooks)


class ConditioningSetDefaultCombine(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return _branch_schema(
            "set_default_combine",
            "Set Default Combine",
            "ConditioningSetDefaultCombine",
            "Set Default Combine",
            combine=True,
            fallback=True,
        )

    @classmethod
    def execute(
        cls,
        *,
        branches: Members[Record],
        hooks: object | None = None,
    ) -> Mapping[str, object]:
        results = _hooks().set_default_conds_and_combine(
            _packets(branches, "existing"), _packets(branches, "added"), hooks=hooks
        )
        return _branch_outputs(branches, results, hooks)


class PairConditioningCombine(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        target = "dinkster.models.pair_conditioning_combine"
        sides = ("positive", "negative")
        names = tuple(f"{side}_{letter}" for letter in "AB" for side in sides)
        outputs = tuple(Output(side, _CONDITIONING, own_row=True) for side in sides)
        case = ReplacementCase.build(
            target,
            input_families={
                "pairs": InputFamilyMapping.from_members(
                    *(
                        InputFamilyMember.build(
                            str(i),
                            inputs={side: MappingSource.copy(f"{side}_{letter}") for side in sides},
                        )
                        for i, letter in enumerate("AB", start=1)
                    )
                )
            },
            outputs={side: side for side in sides},
        )
        return NodeSchema(
            node_type=target,
            display_name="Conditioning Pair Combine",
            category=f"{_CATEGORY}/cond pair",
            body=(
                *outputs,
                Group(
                    "pairs",
                    member=tuple(Input(side, _CONDITIONING) for side in sides),
                    keys=Numbered("", start=1),
                    grows="button",
                    min_members=2,
                    reorderable=True,
                    open_name=False,
                    add_label="Add pair",
                    member_label=Formula('"Pair " + str(index() + 1)'),
                ),
            ),
            search_terms=("Cond Pair Combine", "PairConditioningCombine"),
            replacements=tuple(
                ReplacementRule(
                    source,
                    migration=ReplacementMigration(names),
                    source_body=(*(Input(name, _CONDITIONING) for name in names), *outputs),
                    cases=(case,),
                )
                for source in ("PairConditioningCombine", target)
            ),
        )

    @classmethod
    def execute(cls, *, pairs: Members[Record]) -> Mapping[str, object]:
        return cls.outputs(
            positive=[record for packet in _packets(pairs, "positive") for record in packet],
            negative=[record for packet in _packets(pairs, "negative") for record in packet],
        )


class SetClipHooks(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.set_clip_hooks",
                display_name="Set CLIP Hooks",
                category=f"{_CATEGORY}/clip",
                body=(
                    Input("clip", _CLIP),
                    Input("hooks", _HOOKS, required=False),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "apply_to_conds",
                                _BOOLEAN,
                                default=True,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                            Input(
                                "schedule_clip",
                                _BOOLEAN,
                                default=False,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                    Output("clip", _CLIP),
                ),
                occupies=("gpu",),
            ),
            "SetClipHooks",
        )

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        apply_to_conds: bool = True,
        schedule_clip: bool = False,
        hooks: object | None = None,
    ) -> Mapping[str, object]:
        if hooks is None:
            return cls.outputs(clip=clip)
        inference_hooks = _hooks()
        hook_group = cast(Any, hooks)
        result = clip.clone(disable_dynamic=True)
        if apply_to_conds:
            result.apply_hooks_to_conds = hook_group
        result.patcher.forced_hooks = retain_hook_weights(hook_group.clone(), hook_group)
        result.use_clip_schedule = schedule_clip
        if not result.use_clip_schedule:
            result.patcher.forced_hooks.set_keyframes_on_hooks(None)
        result.patcher.register_all_hook_patches(
            hook_group, inference_hooks.create_target_dict(inference_hooks.EnumWeightTarget.Clip)
        )
        return cls.outputs(clip=result)


class ConditioningTimestepsRange(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.models.conditioning_timesteps_range",
                display_name="Timesteps Range",
                category=_CATEGORY,
                body=(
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
                    Output("TIMESTEPS_RANGE", _TIMESTEPS_RANGE),
                    Output("BEFORE_RANGE", _TIMESTEPS_RANGE),
                    Output("AFTER_RANGE", _TIMESTEPS_RANGE),
                ),
            ),
            "ConditioningTimestepsRange",
        )

    @classmethod
    def execute(
        cls, *, start_percent: float = 0.0, end_percent: float = 1.0
    ) -> Mapping[str, object]:
        return cls.outputs(
            TIMESTEPS_RANGE=(start_percent, end_percent),
            BEFORE_RANGE=(0.0, start_percent),
            AFTER_RANGE=(end_percent, 1.0),
        )
