"""Same-type migrations for the version-1 static image-node interfaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    Choice,
    ComboWidget,
    Group,
    Input,
    InputFamilyMapping,
    MappingSource,
    NodeSchema,
    Option,
    Output,
    OutputFamilyMapping,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    Row,
    Section,
    TypeChoice,
    Use,
    ValueTransform,
)


def _scope(rows: Sequence[object], shared: Mapping[str, object] | None = None) -> list[object]:
    """One scope's rows through the layout boxes, with each Use resolved to its shared row."""
    found: list[object] = []
    for row in rows:
        if isinstance(row, (Section, Row)):
            found.extend(_scope(row.rows, shared))
        elif isinstance(row, Use):
            assert shared is not None
            named = shared[row.id]
            if row.only is not None and isinstance(named, Choice):
                named = replace(named, options=tuple(o for o in named.options if o.key in row.only))
            found.append(named)
        else:
            found.append(row)
    return found


def _option_rows(choice: Choice, option: Option) -> list[object]:
    shared = {getattr(row, "id", ""): row for row in _scope(choice.shared)}
    return _scope(option.rows, shared)


def _choices(schema: NodeSchema) -> tuple[Choice | TypeChoice, ...]:
    return tuple(row for row in _scope(schema.body) if isinstance(row, (Choice, TypeChoice)))


def _groups(schema: NodeSchema) -> tuple[Group, ...]:
    return tuple(row for row in _scope(schema.body) if isinstance(row, Group))


def with_mask_polarity(schema: NodeSchema) -> NodeSchema:
    """Rename polarity controls and migrate both flat and materialized input paths."""
    names = {"alpha_mask_polarity", "alpha_polarity", "mask_polarity"}
    values = {
        "opacity": "coverage",
        "coverage": "coverage",
        "transparency": "transparency",
        "mask_is_opacity": "coverage",
        "mask_is_transparency": "transparency",
    }
    transform = ValueTransform.enum_rename(values)

    def path(value: str) -> str:
        prefix, _, local = value.rpartition(".")
        return _path(prefix, "mask_polarity") if local in names else value

    def entry(value: object) -> object:
        if isinstance(value, Input) and value.id in names:
            assert isinstance(value.widget, ComboWidget)
            return replace(
                value,
                id="mask_polarity",
                default=values[str(value.default)],
                widget=replace(value.widget, options=("coverage", "transparency")),
            )
        if isinstance(value, Use) and value.id in names:
            return replace(value, id="mask_polarity")
        if isinstance(value, (Section, Row)):
            return replace(value, rows=rows(value.rows))
        if isinstance(value, Choice):
            return replace(
                value,
                options=tuple(replace(option, rows=rows(option.rows)) for option in value.options),
                shared=rows(value.shared),
            )
        if isinstance(value, TypeChoice):
            return replace(
                value,
                rows=rows(value.rows),
                variants=tuple(
                    replace(variant, rows=rows(variant.rows)) for variant in value.variants or ()
                )
                or None,
            )
        return value

    def rows(values: Sequence[object]) -> tuple[Any, ...]:
        return tuple(entry(value) for value in values)

    def migrate_cases(case: ReplacementCase, *, dotted: bool) -> tuple[ReplacementCase, ...]:
        mappings: list[tuple[str, MappingSource]] = []
        polarity_source = ""
        polarity_target = ""
        for target, source in case.inputs:
            if dotted:
                source = replace(source, input=target)
            if target.rsplit(".", 1)[-1] in names:
                polarity_source, polarity_target = source.input, path(target)
                source = MappingSource.from_value(source.input, transform)
            mappings.append((path(target), source))
        migrated = replace(case, inputs=tuple(mappings))
        if not polarity_source:
            return (migrated,)
        linked = replace(
            migrated,
            when=ReplacementPredicate.all_of(
                case.when or ReplacementPredicate.always(),
                ReplacementPredicate.input_connected(polarity_source),
            ),
            inputs=tuple(
                (
                    target,
                    MappingSource.copy(polarity_source) if target == polarity_target else source,
                )
                for target, source in mappings
            ),
        )
        return linked, migrated

    entries = _choices(schema)
    defaults = _default_choices(entries)
    states = _states(entries)
    states = [state for state in states if state != defaults] + [defaults]
    cases = tuple(
        case
        for state in states
        for case in migrate_cases(
            _case(schema, state, fallback=state == defaults, current_only_inputs=frozenset()),
            dotted=True,
        )
    )
    historical = tuple(
        target
        for state in states
        for target, _ in _case(schema, state, fallback=True, current_only_inputs=frozenset()).inputs
        if target not in {spec.id for spec in schema.inputs} or target in names
    )
    rule = ReplacementRule(
        from_type=schema.node_type,
        cases=cases,
        migration=ReplacementMigration(
            tuple(
                dict.fromkeys(
                    (
                        *historical,
                        *(entry.id for entry in entries if isinstance(entry, Choice)),
                    )
                )
            )
        ),
    )
    return replace(
        schema,
        version=schema.version + 1,
        body=rows(schema.body),
        replacements=(
            rule,
            *(
                replace(
                    old_rule,
                    cases=tuple(
                        migrated
                        for case in old_rule.cases
                        for migrated in migrate_cases(case, dotted=False)
                    ),
                )
                for old_rule in schema.replacements
            ),
        ),
    )


def _path(prefix: str, local: str) -> str:
    return f"{prefix}.{local}" if prefix else local


def _merge_states(left: list[dict[str, str]], right: list[dict[str, str]]) -> list[dict[str, str]]:
    return [dict((*first.items(), *second.items())) for first in left for second in right]


def _entry_states(
    entry: object,
    prefix: str,
    current_only_choices: Mapping[str, frozenset[str]],
) -> list[dict[str, str]]:
    if isinstance(entry, Choice):
        construct = _path(prefix, entry.id)
        states: list[dict[str, str]] = []
        for option in entry.options:
            if option.key in current_only_choices.get(construct, frozenset()):
                continue
            children = _states(_option_rows(entry, option), construct, current_only_choices)
            states.extend(dict(((construct, option.key), *child.items())) for child in children)
        return states
    if isinstance(entry, TypeChoice):
        if entry.variants is None:
            raise ValueError("version-1 image migrations require closed dynamic slots")
        construct = _path(prefix, entry.id)
        states = [{}] if not entry.required else []
        for variant in entry.variants:
            children = _states(
                (*_scope(entry.rows), *_scope(variant.rows)),
                construct,
                current_only_choices,
            )
            states.extend(dict(((construct, variant.key), *child.items())) for child in children)
        return states
    return [{}]


def _states(
    entries: Sequence[object],
    prefix: str = "",
    current_only_choices: Mapping[str, frozenset[str]] | None = None,
) -> list[dict[str, str]]:
    current_only_choices = current_only_choices or {}
    states: list[dict[str, str]] = [{}]
    for entry in entries:
        states = _merge_states(
            states,
            _entry_states(entry, prefix, current_only_choices),
        )
    return states


def _default_choices(entries: Sequence[object], prefix: str = "") -> dict[str, str]:
    choices: dict[str, str] = {}
    for entry in entries:
        if not isinstance(entry, Choice):
            continue
        if entry.default is None:
            raise ValueError(f"version-1 image migration requires a default for {entry.id}")
        construct = _path(prefix, entry.id)
        choices[construct] = entry.default
        option = entry.option(entry.default)
        assert option is not None
        choices.update(_default_choices(_option_rows(entry, option), construct))
    return choices


def _dynamic_ids(entries: Sequence[object]) -> tuple[str, ...]:
    ids: list[str] = []

    def collect(children: Sequence[object]) -> None:
        for entry in children:
            if isinstance(entry, (Input, Group, Choice, TypeChoice)):
                if entry.id not in ids:
                    ids.append(entry.id)
            if isinstance(entry, Choice):
                for option in entry.options:
                    collect(_option_rows(entry, option))
            elif isinstance(entry, TypeChoice):
                collect(_scope(entry.rows))
                for variant in entry.variants or ():
                    collect(_scope(variant.rows))

    collect(entries)
    return tuple(ids)


def _active_interface(
    entries: Sequence[object], choices: dict[str, str], prefix: str = ""
) -> tuple[list[tuple[str, str]], list[tuple[str, str, str, bool]]]:
    inputs: list[tuple[str, str]] = []
    constructs: list[tuple[str, str, str, bool]] = []
    for entry in entries:
        path = (
            _path(prefix, entry.id) if isinstance(entry, (Input, Group, Choice, TypeChoice)) else ""
        )
        if isinstance(entry, Input):
            inputs.append((path, entry.id))
        elif isinstance(entry, Choice):
            choice = choices[path]
            constructs.append((path, entry.id, choice, False))
            option = entry.option(choice)
            assert option is not None
            child_inputs, child_constructs = _active_interface(
                _option_rows(entry, option), choices, path
            )
            inputs.extend(child_inputs)
            constructs.extend(child_constructs)
        elif isinstance(entry, TypeChoice) and path in choices:
            choice = choices[path]
            constructs.append((path, entry.id, choice, True))
            inputs.append((path, entry.id))
            variant = entry.variant(choice)
            assert variant is not None
            child_inputs, child_constructs = _active_interface(
                (*_scope(entry.rows), *_scope(variant.rows)), choices, path
            )
            inputs.extend(child_inputs)
            constructs.extend(child_constructs)
    return inputs, constructs


def _active_source(input_id: str) -> ReplacementPredicate:
    return ReplacementPredicate.any_of(
        ReplacementPredicate.input_connected(input_id),
        ReplacementPredicate.all_of(
            ReplacementPredicate.value_present(input_id),
            ReplacementPredicate.not_(ReplacementPredicate.value_equals(input_id, None)),
        ),
    )


def _input_family_mappings(schema: NodeSchema) -> dict[str, InputFamilyMapping]:
    mappings: dict[str, InputFamilyMapping] = {}
    for group in _groups(schema):
        if isinstance(group.value, Output):
            continue
        template = (group.value,) if group.value is not None else tuple(_scope(group.member or ()))
        if not all(isinstance(entry, Input) for entry in template):
            raise ValueError("version-1 image migrations require static input-family templates")
        mappings[group.id] = InputFamilyMapping.copy(
            group.id,
            inputs={entry.id: MappingSource.copy(entry.id) for entry in template},  # type: ignore[union-attr]
        )
    return mappings


def _case(
    schema: NodeSchema,
    choices: dict[str, str],
    *,
    fallback: bool,
    current_only_inputs: frozenset[str],
) -> ReplacementCase:
    active_inputs, constructs = _active_interface(_choices(schema), choices)
    mappings = {
        spec.id: MappingSource.copy(spec.id)
        for spec in schema.inputs
        if spec.id not in current_only_inputs
    }
    mappings.update(
        {
            path: MappingSource.copy(input_id)
            for path, input_id in active_inputs
            if input_id not in current_only_inputs
        }
    )
    predicates: list[ReplacementPredicate] = []
    if not fallback:
        historical_constructs: list[str] = []
        for _path_value, logical, _choice, slot in constructs:
            if (
                not slot
                and not (schema.node_type == "dinkster.image.crop" and logical == "source")
                and logical not in historical_constructs
            ):
                historical_constructs.append(logical)
        predicates.extend(
            ReplacementPredicate.not_(ReplacementPredicate.input_connected(input_id))
            for input_id in historical_constructs
        )
        for _path, logical, choice, slot in constructs:
            if slot:
                predicates.append(_active_source(logical))
            elif schema.node_type == "dinkster.image.crop" and logical == "source":
                if choice in ("region", "mask"):
                    predicates.append(_active_source(choice))
            else:
                predicates.append(ReplacementPredicate.value_equals(logical, choice))
    return ReplacementCase.build(
        schema.node_type,
        when=None if fallback else ReplacementPredicate.all_of(*predicates),
        slot_variants=choices,
        inputs=mappings,
        input_families=_input_family_mappings(schema),
        output_families={
            group.id: OutputFamilyMapping.copy(group.id)
            for group in _groups(schema)
            if isinstance(group.value, Output)
        },
        outputs={output.id: output.id for output in schema.outputs},
    )


def with_v1_migration(
    schema: NodeSchema,
    *,
    current_only_inputs: frozenset[str] = frozenset(),
    current_only_choices: Mapping[str, frozenset[str]] | None = None,
) -> NodeSchema:
    """Attach a flat-version-1 migration rule to a dynamic image schema."""
    current_only_choices = current_only_choices or {}
    entries = _choices(schema)
    historical = [
        input_id for input_id in _dynamic_ids(entries) if input_id not in current_only_inputs
    ]
    if schema.node_type == "dinkster.image.crop":
        historical.remove("source")
    defaults = _default_choices(entries)
    states = _states(entries, current_only_choices=current_only_choices)
    slot_ids = {entry.id for entry in entries if isinstance(entry, TypeChoice)}
    states.sort(
        key=lambda choices: (
            0 if choices.get("source") == "region" else 1 if choices.get("source") == "mask" else 2,
            -sum(path in slot_ids for path in choices),
        )
    )
    cases = [
        _case(
            schema,
            choices,
            fallback=False,
            current_only_inputs=current_only_inputs,
        )
        for choices in states
        if choices != defaults
    ]
    cases.append(
        _case(
            schema,
            defaults,
            fallback=True,
            current_only_inputs=current_only_inputs,
        )
    )
    rule = ReplacementRule(
        from_type=schema.node_type,
        cases=tuple(cases),
        migration=ReplacementMigration(tuple(historical)),
    )
    return replace(schema, replacements=(*schema.replacements, rule))
