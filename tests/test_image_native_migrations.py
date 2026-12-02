from __future__ import annotations

import base64
import json
import zlib
from collections.abc import Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any, cast

from dinkster_image._draft_initialization import IMAGE_NODES
from dinkster_schema import (
    Choice,
    ColorWidget,
    ComboWidget,
    Group,
    Input,
    MappingSource,
    NodeSchema,
    ReplacementPredicate,
    ReplacementRule,
    TypeChoice,
    TypeExpr,
    schema_from_wire,
)

from tests.body_rows import placed_rows, scope

# Generated from commit 681f529b5eb80554d28ef836016bf78a7c4654f3.
FIXTURE = Path(__file__).parent / "fixtures" / "image_native_v1.json.zlib.b85"


def _fixture_bytes() -> bytes:
    encoded = b"".join(FIXTURE.read_bytes().split())
    return zlib.decompress(base64.b85decode(encoded))


def _native_scalar_type_expressions(value: Any) -> Any:
    scalar_types = {
        "core.int": "INT",
        "core.float": "FLOAT",
        "core.string": "STRING",
        "core.combo": "COMBO",
        "core.boolean": "BOOLEAN",
        "dinkster.image": "IMAGE",
        "dinkster.mask": "MASK",
    }
    if isinstance(value, list):
        return [_native_scalar_type_expressions(item) for item in value]
    if not isinstance(value, dict):
        return value
    converted = {key: _native_scalar_type_expressions(item) for key, item in value.items()}
    types = converted.get("types")
    if converted.get("kind") == "concrete" and isinstance(types, list):
        converted["types"] = [scalar_types.get(item, item) for item in types]
    return converted


def _body_wire(wire: dict[str, Any]) -> dict[str, Any]:
    """A frozen version-1 flat interface's inputs and outputs as the body wire read today.

    The wire no longer carries an input's ``advanced`` mark; it is layout and is dropped."""
    body = [
        {
            "kind": entry["role"],
            **{key: value for key, value in entry.items() if key not in ("role", "advanced")},
        }
        for entry in cast("list[dict[str, Any]]", wire["interface"])
        if entry["role"] in ("input", "output")
    ]
    rest = {key: value for key, value in wire.items() if key != "interface"}
    return {**rest, "schemaVersion": 2, "interface": [], "body": body}


@cache
def _v1_schemas() -> dict[str, NodeSchema]:
    wires = cast(
        "list[dict[str, Any]]", _native_scalar_type_expressions(json.loads(_fixture_bytes()))
    )
    return {schema.node_type: schema for schema in map(schema_from_wire, map(_body_wire, wires))}


@cache
def _current_schemas() -> dict[str, NodeSchema]:
    return {
        schema.node_type: schema
        for node in IMAGE_NODES
        if (schema := node.schema()).node_type in _v1_schemas()
    }


def _migration(schema: NodeSchema) -> ReplacementRule:
    rules = tuple(rule for rule in schema.replacements if rule.migration is not None)
    if schema.node_type in {"dinkster.image.composite", "dinkster.mask.to_image"}:
        rules = rules[-1:]
    if schema.node_type == "dinkster.image.resize":
        rules = tuple(
            rule
            for rule in rules
            if rule.migration is not None and "target" in rule.migration.historical_inputs
        )
    (rule,) = rules
    return rule


def _resize_migrations() -> tuple[ReplacementRule, ReplacementRule]:
    rules = tuple(
        rule
        for rule in _current_schemas()["dinkster.image.resize"].replacements
        if rule.migration is not None
    )
    assert len(rules) == 2
    dotted = next(
        rule
        for rule in rules
        if rule.migration is not None and "compatibility.target" in rule.migration.historical_inputs
    )
    flat = next(
        rule
        for rule in rules
        if rule.migration is not None and "target" in rule.migration.historical_inputs
    )
    return dotted, flat


def _dynamic_rows(schema: NodeSchema) -> list[object]:
    """Every row inside the node's top-level choices and type choices, the choices included,
    with each Use as the place shows it."""

    def walk(rows: Sequence[object]) -> list[object]:
        found: list[object] = []
        for row in rows:
            found.append(row)
            if isinstance(row, Group):
                found.extend(
                    walk((row.value,) if row.value is not None else scope(row.member or ()))
                )
            elif isinstance(row, Choice):
                for option in row.options:
                    found.extend(walk(placed_rows(row, option)))
            elif isinstance(row, TypeChoice):
                found.extend(walk(scope(row.rows)))
                for variant in row.variants or ():
                    found.extend(walk(scope(variant.rows)))
        return found

    return walk([row for row in scope(schema.body) if isinstance(row, (Choice, TypeChoice))])


def _matches(predicate: ReplacementPredicate, kind: str, input_id: str) -> bool:
    return (predicate.kind == kind and predicate.input == input_id) or any(
        _matches(child, kind, input_id) for child in predicate.of
    )


def _matches_value(predicate: ReplacementPredicate, input_id: str, value: object) -> bool:
    return (
        predicate.kind == "valueEquals" and predicate.input == input_id and predicate.value == value
    ) or any(_matches_value(child, input_id, value) for child in predicate.of)


def _rejects_connected(predicate: ReplacementPredicate, input_id: str) -> bool:
    return any(
        child.kind == "inputConnected" and child.input == input_id
        for negation in _predicates(predicate, "not")
        for child in negation.of
    )


def _predicates(predicate: ReplacementPredicate, kind: str) -> tuple[ReplacementPredicate, ...]:
    return (
        *((predicate,) if predicate.kind == kind else ()),
        *(match for child in predicate.of for match in _predicates(child, kind)),
    )


def test_dynamic_inputs_preserve_v1_types_defaults_and_options() -> None:
    for node_type, current in _current_schemas().items():
        if node_type == "dinkster.image.resize":
            continue
        old_inputs = {spec.id: spec for spec in _v1_schemas()[node_type].inputs}
        entries = _dynamic_rows(current)
        assert entries
        for entry in entries:
            if isinstance(entry, Input) and entry.id == "mask_polarity":
                assert isinstance(entry.widget, ComboWidget)
                assert entry.widget.options == ("coverage", "transparency")
                assert entry.default == "coverage"
                continue
            old = old_inputs.get(cast("Any", entry).id)
            if old is None:
                assert (node_type, cast("Any", entry).id) in {
                    ("dinkster.image.crop", "source"),
                    ("dinkster.mask.morphology", "minimum_area"),
                    ("dinkster.mask.morphology", "connectivity"),
                }
                continue
            if isinstance(entry, Input):
                expected_type = (
                    TypeExpr.concrete("REGION")
                    if old.type == TypeExpr.concrete("dinkster.region")
                    else old.type
                )
                expected_widget = old.widget
                # These fields use opacity, so they declare it (comfy-vibe-station#1233).
                if (node_type, entry.id) in {
                    ("dinkster.image.to_mask", "color"),
                    ("dinkster.image.generate", "color_a"),
                    ("dinkster.image.generate", "color_b"),
                }:
                    assert isinstance(expected_widget, ColorWidget)
                    expected_widget = replace(expected_widget, alpha=True)
                assert (entry.type, entry.default, entry.widget) == (
                    expected_type,
                    old.default,
                    expected_widget,
                )
            elif isinstance(entry, Choice):
                assert entry.default == old.default
                assert isinstance(old.widget, ComboWidget)
                assert isinstance(old.widget.options, tuple)
                current_only = {option.key for option in entry.options} - set(old.widget.options)
                assert current_only <= {
                    "fill_holes",
                    "pad_edge",
                    "pad_edge_pixel",
                    "pillarbox_blur",
                    "pingpong",
                    "remove_small_components",
                    "total_pixels",
                }
            elif isinstance(entry, TypeChoice):
                assert entry.variants is not None
                assert {variant.type for variant in entry.variants} == {old.type}


def test_resize_v3_and_v1_migrations_map_legacy_mechanics_to_intents() -> None:
    dotted, flat = _resize_migrations()
    assert len(dotted.cases) == 129
    assert len(flat.cases) == 101
    assert dotted.note == flat.note
    assert dotted.note is not None and "center-fit uses centered fill" in dotted.note

    v3_pad_edge = next(
        case
        for case in dotted.cases
        if case.when is not None
        and _matches_value(case.when, "compatibility", "kjnodes_v2")
        and _matches_value(case.when, "compatibility.mode", "pad_edge")
        and _matches_value(case.when, "compatibility.anchor", "disabled")
    )
    assert dict(v3_pad_edge.slot_variants) == {
        "target": "dimensions",
        "mode": "pad",
        "divisibility": "crop",
        "mode.mode_padding": "edge_average",
    }
    assert dict(v3_pad_edge.inputs)["mode.mode_anchor"] == MappingSource.constant("center")

    center_fit_cases = [
        case
        for case in dotted.cases
        if case.when is not None
        and _matches_value(case.when, "compatibility", "kjnodes_v1")
        and _matches_value(case.when, "compatibility.mode", "fit")
        and _matches_value(case.when, "compatibility.anchor", "center")
    ]
    assert len(center_fit_cases) == 2
    assert all(dict(case.slot_variants)["mode"] == "fill" for case in center_fit_cases)

    pixel_cases = [
        case
        for case in dotted.cases
        if case.when is not None and _matches_value(case.when, "compatibility.mode", "total_pixels")
    ]
    assert len(pixel_cases) == 4
    assert all("pixels:values" in dict(case.input_families) for case in pixel_cases)
    assert all(dict(case.slot_variants)["target"] == "total_pixels" for case in pixel_cases)

    flat_source_modes = {
        predicate.value
        for case in flat.cases
        if case.when is not None
        for predicate in _predicates(case.when, "valueEquals")
        if predicate.input == "mode"
    }
    assert flat_source_modes == {"stretch", "fit", "fill", "pad"}
    assert all("pixels:values" not in dict(case.input_families) for case in flat.cases)


def test_known_dynamic_selector_cases_fail_closed_on_connections() -> None:
    for node_type, schema in _current_schemas().items():
        if node_type == "dinkster.image.resize":
            continue
        for case in _migration(schema).cases[:-1]:
            assert case.when is not None
            for path, _choice in case.slot_variants:
                input_id = path.rsplit(".", 1)[-1]
                if (node_type, input_id) in {
                    ("dinkster.image.crop", "source"),
                    ("dinkster.image.composite", "mask"),
                }:
                    continue
                assert _rejects_connected(case.when, input_id), (node_type, path)


def test_image_to_mask_has_seven_cases_and_safe_default_fallback() -> None:
    rule = _migration(_current_schemas()["dinkster.image.to_mask"])
    assert len(rule.cases) == 7
    for case in rule.cases[:-1]:
        assert case.when is not None
        assert _rejects_connected(case.when, "policy")
        assert _rejects_connected(case.when, "color_source")

    fallback = rule.cases[-1]
    assert dict(fallback.slot_variants) == {"policy": "channel"}
    assert not {"policy", "color_source"} & {
        mapping.input for _target, mapping in fallback.inputs if mapping.kind != "constant"
    }


def test_crop_prefers_region_then_mask_then_coordinates() -> None:
    cases = _migration(_current_schemas()["dinkster.image.crop"]).cases
    sources = [dict(case.slot_variants)["source"] for case in cases]
    assert sources == [
        "region",
        "region",
        "region",
        "mask",
        "mask",
        "mask",
        "coordinates",
        "coordinates",
        "coordinates",
    ]
    assert cases[0].when is not None and _matches(cases[0].when, "inputConnected", "region")
    assert cases[3].when is not None and _matches(cases[3].when, "inputConnected", "mask")


def test_composite_optional_mask_is_consumed_once_when_selected() -> None:
    cases = _migration(_current_schemas()["dinkster.image.composite"]).cases
    selected = [case for case in cases if dict(case.slot_variants).get("mask") == "mask"]
    assert len(selected) == 6
    for case in selected:
        consumers = [
            target
            for target, mapping in case.inputs
            if mapping.input == "mask" and mapping.kind in ("copy", "link")
        ]
        assert consumers == ["mask"]
    for case in cases:
        assert not any(link.to == "mask" for link in case.links)
