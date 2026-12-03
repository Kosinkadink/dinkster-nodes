"""The accepted pack cut preserves every ported class and a loadable identity."""

from __future__ import annotations

import json
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest
from dinkster_api.v1 import Group, Input, with_identity_replacement
from dinkster_graph import Graph, GraphNode, migrate_node_replacements
from dinkster_schema import Node, NodeSchema
from dinkster_schema.replace import rule_to_wire, validate_replacement_references
from dinkster_schema.wire import schema_from_wire, schema_to_wire
from dinkster_text.text import StringConcatenate, StringFormat
from dinkster_workers import load_manifest
from dinkster_workers.catalog import read_catalog
from dinkster_workers.doctor import prepare_catalog
from dinkster_workers.manifest import resolve_entry


@pytest.mark.parametrize(
    "manifest_path", sorted(Path("packages").glob("dinkster-nodes-*/dinkster-pack.toml"))
)
def test_first_party_catalogs_prepare_for_runtime(manifest_path: Path) -> None:
    report = prepare_catalog(manifest_path)
    assert report.ok, report.to_json()
    assert read_catalog(load_manifest(manifest_path)) is not None


def test_first_party_nodes_show_names_instead_of_ids() -> None:
    missing = []
    for path in Path("packages").glob("dinkster-nodes-*/dinkster-pack.toml"):
        manifest = load_manifest(path)
        english = next(
            (
                json.loads(catalog.data)
                for catalog in manifest.locale_catalogs
                if catalog.locale == "en"
            ),
            {},
        )
        nodes = resolve_entry(manifest.nodes_entry)
        assert isinstance(nodes, (list, tuple))
        for node in nodes:
            schema = node.schema()
            name = (
                english.get("nodes", {})
                .get(schema.node_type, {})
                .get("displayName", schema.display_name)
            )
            if not name.strip() or name == schema.node_type:
                missing.append(schema.node_type)
    assert not missing, f"First-party nodes displayed by id: {sorted(missing)}"


def _source_schemas() -> dict[str, NodeSchema]:
    schemas = {}
    for path in Path("packages").glob("dinkster-nodes-*/dinkster-pack.toml"):
        manifest = load_manifest(path)
        nodes = resolve_entry(manifest.nodes_entry)
        assert isinstance(nodes, (list, tuple))
        for node in nodes:
            assert isinstance(node, type) and issubclass(node, Node)
            schema = node.schema()
            for rule in schema.replacements:
                assert rule.from_type not in schemas
                schemas[rule.from_type] = schema
    return schemas


def test_first_party_nodes_do_not_serve_deprecated_titles() -> None:
    deprecated = []
    for path in Path("packages").glob("dinkster-nodes-*/dinkster-pack.toml"):
        manifest = load_manifest(path)
        nodes = resolve_entry(manifest.nodes_entry)
        assert isinstance(nodes, (list, tuple))
        for node in nodes:
            schema = node.schema()
            if "DEPRECATED" in schema.display_name.upper() or schema.deprecation is not None:
                deprecated.append(schema.node_type)
    assert not deprecated, f"Deprecated first-party nodes are still served: {sorted(deprecated)}"


@pytest.mark.parametrize("display_name", ["", "Authored name"])
def test_identity_replacement_preserves_authored_id(display_name: str) -> None:
    schema = NodeSchema(
        node_type="independent.pack.join",
        display_name=display_name,
        search_terms=("join", "ExternalJoin"),
    )
    declared = with_identity_replacement(schema, "ExternalJoin")
    assert declared.node_type == "independent.pack.join"
    assert declared.display_name == (display_name or "ExternalJoin")
    assert declared.search_terms == ("join", "ExternalJoin")
    assert len(declared.replacements) == 1
    assert declared.replacements[0].from_type == "ExternalJoin"
    assert declared.replacements[0].cases[0].to == "independent.pack.join"
    assert schema.replacements == ()


def test_retained_image_classes_have_ordinary_identity_rules() -> None:
    from dinkster_image.ported.compare import NativeImageCompare
    from dinkster_image.ported.glsl import NativeGlslShader

    schemas = []
    for node, expected, source in (
        (NativeImageCompare, "dinkster.image.image_compare", "ImageCompare"),
        (NativeGlslShader, "dinkster.image.glsl_shader", "GLSLShader"),
    ):
        renamed = node.schema()
        assert renamed.node_type == expected
        assert len(renamed.replacements) == 1
        assert renamed.replacements[0].from_type == source
        assert renamed.replacements[0].migration is None
        schemas.append(renamed)
    assert {schema.replacements[0].from_type for schema in schemas} == {
        "ImageCompare",
        "GLSLShader",
    }


def test_first_party_rules_preserve_flat_and_group_values() -> None:
    schema = StringConcatenate.schema()
    original = replace(schema, node_type="StringConcatenate", replacements=(), search_terms=())
    family = StringFormat.schema()
    graph = Graph(
        {
            "flat": GraphNode(
                "StringConcatenate", {"string_a": "left", "string_b": "RIGHT", "delimiter": "/"}
            ),
            "dynamic": GraphNode("StringFormat", {"values.z": "last", "f_string": "{z}"}),
        }
    )
    migrated = migrate_node_replacements(
        graph, {schema.node_type: schema, family.node_type: family}
    )
    flat = migrated.nodes["flat"]
    assert isinstance(flat, GraphNode)
    assert (flat.node_type, dict(flat.inputs)) == (
        "dinkster.text.string_concatenate",
        {"string_a": "left", "string_b": "RIGHT", "delimiter": "/"},
    )
    dynamic = migrated.nodes["dynamic"]
    assert isinstance(dynamic, GraphNode)
    assert (dynamic.node_type, dict(dynamic.inputs)) == (
        "dinkster.text.string_format",
        {"values.z": "last", "f_string": "{z}"},
    )
    assert schema.inputs == original.inputs
    assert schema.outputs == original.outputs
    assert schema.search_terms == (*original.search_terms, "StringConcatenate")
    assert family.replacements[0].cases[0].input_families[0][1].source_template == ("value",)


def test_translation_interfaces_retain_positional_order_after_json_round_trip() -> None:
    flat, family = json.loads(
        json.dumps(
            [
                {"rule": rule_to_wire(schema.replacements[0]), "schema": schema_to_wire(schema)}
                for schema in (StringConcatenate.schema(), StringFormat.schema())
            ]
        )
    )
    assert [item["rule"]["from"] for item in (flat, family)] == [
        "StringConcatenate",
        "StringFormat",
    ]
    assert flat["schema"]["nodeType"] == "dinkster.text.string_concatenate"
    assert [entry["id"] for entry in flat["schema"]["body"]] == [
        "string_a",
        "string_b",
        "delimiter",
        "STRING",
    ]
    assert [entry["id"] for entry in family["schema"]["body"]] == [
        "values",
        "f_string",
        "STRING",
    ]
    assert family["schema"]["body"][0]["keys"] == {"named": list("abcdefghijklmnopqrstuvwxyz")}
    assert family["schema"]["body"][0]["value"]["id"] == "value"
    assert family["schema"]["body"][1]["default"] == "{a}"
    assert family["schema"]["body"][1]["widget"] == {"type": "STRING", "multiline": True}
    decoded = schema_from_wire(family["schema"])
    assert decoded.node_type == "dinkster.text.string_format"
    assert tuple(row.id for row in decoded.body if isinstance(row, (Group, Input))) == (
        "values",
        "f_string",
    )
    assert decoded.replacements[0].from_type == "StringFormat"


@pytest.mark.parametrize(
    "source",
    [
        "ReferenceMultiLatent",
        "TextEncodeMOSSImageEdit",
        "MergeSplat",
        "MergeMeshes",
        "ComfyAndNode",
        "ComfyOrNode",
        "ComfyMathExpression",
        "CreateList",
        "ConcatenateVideo",
    ],
)
def test_renamed_prefixed_families_validate_without_serving_the_source(source: str) -> None:
    schema = _source_schemas()[source]
    original = replace(schema, replacements=())
    assert with_identity_replacement(original, source) == replace(
        schema, replacements=schema.replacements[:1]
    )
    assert validate_replacement_references({schema.node_type: schema}) == ()
    assert schema.body == original.body
    assert schema.replacements[0].from_type == source
    assert schema.replacements[0].migration is None
    for case in schema.replacements[0].cases:
        for family, mapping in case.input_families:
            assert mapping.source_family == family
            assert mapping.member_ids is None


def test_nested_rename_rules_map_only_the_selected_branch_inputs() -> None:
    schema = _source_schemas()["BuildPoseFile"]
    assert validate_replacement_references({schema.node_type: schema}) == ()
    rule = schema.replacements[-1]
    case = next(
        case
        for case in rule.cases
        if dict(case.slot_variants)
        == {
            "format": "glb",
            "format.mesh_style": "body_mesh",
            "format.mesh_style.bone_vis": "octahedrons",
            "format.mesh_style.shader": "rainbow",
        }
    )
    mappings = dict(case.inputs)
    assert (
        mappings["format.mesh_style.bone_vis.bone_vis_radius_m"].input
        == "format.mesh_style.bone_vis.bone_vis_radius_m"
    )
    assert (
        mappings["format.mesh_style.shader.rainbow_tilt_z"].input
        == "format.mesh_style.shader.rainbow_tilt_z"
    )
    assert "format.units" not in mappings
    assert len(rule.cases) == 12  # 2 bone modes * 4 shaders, 3 other GLB styles, BVH.


@pytest.mark.parametrize(
    ("pack", "required"),
    [
        ("3d", {"MESH", "SPLAT", "VOXEL", "LOAD3D_CAMERA", "LOAD3D_MODEL_INFO", "VIDEO"}),
        ("3d_models", {"MODEL", "VAE", "CONDITIONING", "LATENT", "SHAPE_SUBDIVIDES"}),
        ("vision_background_removal", {"ASSET", "BACKGROUND_REMOVAL"}),
        ("vision_marigold", {"IMAGE"}),
        ("vision_moge", {"ASSET", "MOGE_MODEL", "MOGE_GEOMETRY", "MESH"}),
        ("vision_rtdetr", {"MODEL", "BOUNDING_BOX"}),
        ("vision_sam3", {"MODEL", "CONDITIONING", "BOUNDING_BOX", "SAM3_TRACK_DATA"}),
        ("vision_sdpose", {"MODEL", "VAE", "BOUNDING_BOX", "POSE_KEYPOINT"}),
    ],
)
def test_geometry_and_vision_hooks_do_not_register_unrelated_family_codecs(
    pack: str, required: set[str]
) -> None:
    from dinkster_values import TypeRegistry, register_core_types

    registry = TypeRegistry()
    register_core_types(registry)
    hook = import_module(f"dinkster_{pack}").register_types
    hook(registry)
    assert required <= set(registry.type_ids())
    assert not {
        "DA3_MODEL",
        "DA3_GEOMETRY",
        "SAM3D_BODY_MODEL",
        "MHR_POSE_DATA",
        "FACE_DETECTION_MODEL",
        "FACE_LANDMARKS",
        "PHOTOMAKER",
        "INTERP_MODEL",
        "OPTICAL_FLOW",
        "WAN_CAMERA_EMBEDDING",
        "TRACKS",
        "IC_LORA_PARAMETERS",
    } & set(registry.type_ids())
    specs = {type_id: registry.spec(type_id) for type_id in required}
    hook(registry)
    assert all(registry.spec(type_id) is spec for type_id, spec in specs.items())
