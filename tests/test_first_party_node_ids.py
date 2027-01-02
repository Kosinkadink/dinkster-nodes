"""The accepted pack cut preserves every ported class and a loadable identity."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest
from dinkster_api.v1 import with_identity_replacement
from dinkster_graph import Graph, GraphNode, migrate_node_replacements
from dinkster_schema import Node, NodeSchema, schema_to_wire
from dinkster_schema.replace import rule_to_wire, validate_replacement_references
from dinkster_utilities.text.text import StringConcatenate, StringFormat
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
    manifest = load_manifest(manifest_path)
    assert read_catalog(manifest) is not None
    # The loader drops a [[pack.removed]] entry without an English note.
    assert not manifest.removed_problems


# Existing authored labels, not precedents. Delete entries as the rows are corrected.
_LEGACY_LABELS = {
    ("dinkster.sd.un_clip_conditioning", "title", "unCLIP Conditioning"),
    ("dinkster.models.load_clip", "encoder", "Encoder"),
    ("dinkster.models.model_merge_blocks_v2", "layout", "Layout"),
    ("dinkster.models.execution_preferences", "gpu_count", "GPU count"),
    ("dinkster.models.execution_preferences", "strategy", "multi-GPU mode"),
    ("dinkster.models.conditioning_branches_set_properties", "added", "New"),
    ("dinkster.models.conditioning_branches_set_properties_and_combine", "added", "New"),
    ("dinkster.models.conditioning_branches_set_default_combine", "added", "Default"),
    ("dinkster.models.vae_loader", "vae_name", "VAE"),
    ("dinkster.models.control_net_loader", "control_net_name", "ControlNet"),
    ("dinkster.models.diff_control_net_loader", "control_net_name", "ControlNet"),
    ("dinkster.models.unet_loader", "dequant_dtype", "GGUF decode precision"),
    ("dinkster.models.unet_loader", "patch_dtype", "GGUF patch precision"),
    ("dinkster.models.unet_loader", "patch_on_device", "Keep GGUF patches on device"),
    ("dinkster.models.clip_vision_loader", "clip_name", "CLIP"),
    ("dinkster.image.load_image", "channels", "Alpha"),
    ("dinkster.image.load_images", "channels", "Alpha"),
    ("dinkster.video.load_video_preview", "unit", "Trim"),
    ("dinkster.video.load_video_preview", "frames", "Frame Selection"),
    ("dinkster.video.load_video_preview", "max_output_frames", "Max output frames"),
    ("dinkster.utilities.unpack", "set_count", "Set count"),
    ("dinkster.sd.gligen_loader", "gligen_name", "GLIGEN"),
    ("dinkster.sd.photo_maker_loader", "photomaker_model_name", "PhotoMaker"),
} | {
    (f"dinkster.models.{node}", "lora_name", "LoRA")
    for node in (
        "create_hook_lora",
        "create_hook_lora_model_only",
        "lora_loader",
        "lora_loader_model_only",
        "load_lora_model",
        "load_lora_text_encoder",
        "lora_loader_bypass",
        "lora_loader_bypass_model_only",
    )
}


def _label_problems(node: str, body: object, option: str = "") -> Iterator[tuple[str, str, str]]:
    # Walk all alternatives, including shared rows and ordered member templates.
    if isinstance(body, list):
        for child in body:
            yield from _label_problems(node, child, option)
    if not isinstance(body, dict):
        return
    kind, key = body.get("kind"), body.get("id", "")
    for field in ("label", "memberLabel"):
        label = body.get(field)
        if not isinstance(label, str) or not label:
            continue
        if kind == "section" or (kind == "group" and (field == "label" or "member" in body)):
            if label[0].islower() or "_" in label:
                yield node, key, label
        elif kind in ("input", "output", "choice", "typeChoice", "use", "button", "group"):
            # Existing model layouts expose the exact checkpoint block keys.
            block = (
                node == "dinkster.models.model_merge_blocks_v2"
                and kind == "input"
                and option
                and key == f"{option}_{label}"
            )
            if not block and (label != label.lower() or "_" in label):
                yield node, key, label
    if node in ("dinkster.utilities.primitive_int", "dinkster.utilities.primitive_float"):
        label = body.get("label")
        if key in ("minimum", "maximum") and label != key[:3]:
            yield node, key, str(label)
    for field in ("rows", "member", "value", "shared", "options", "variants"):
        if field in body:
            yield from _label_problems(node, body[field], body.get("key", option))


def test_first_party_english_names_match_declarations() -> None:
    missing = []
    mismatched = []
    problems = set()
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
            if name != schema.display_name:
                mismatched.append(f"{schema.node_type}: {name!r} != {schema.display_name!r}")
            if name[:1].islower() or "_" in name:
                problems.add((schema.node_type, "title", name))
            wire = schema_to_wire(schema)
            problems.update(_label_problems(schema.node_type, wire["body"]))
            problems.update(_label_problems(schema.node_type, wire["interface"]))
    assert not missing, f"First-party nodes displayed by id: {sorted(missing)}"
    assert not mismatched, "English names differ from declarations:\n" + "\n".join(
        sorted(mismatched)
    )
    assert problems == _LEGACY_LABELS, (
        f"See docs/node-design.md. New label problems: {sorted(problems - _LEGACY_LABELS)}; "
        f"remove fixed exceptions: {sorted(_LEGACY_LABELS - problems)}"
    )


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


def test_fixed_conversions_keep_rounding_and_limits_without_arithmetic_nodes() -> None:
    sources = _source_schemas()
    schemas = {schema.node_type: schema for schema in sources.values()}
    graph = Graph(
        {
            "save": GraphNode("SaveImageKJ", {"format": "avif", "quality": 50}),
            "turn": GraphNode("OffsetMask", {"angle": 17}),
            "ignore": GraphNode("OffsetMask", {"angle": -45}),
            "repeat": GraphNode("VHS_DuplicateLatents", {"multiply_by": 65}),
        }
    )
    nodes = migrate_node_replacements(graph, schemas).nodes
    for key, field, expected in (
        ("save", "format.quality", 68),
        ("turn", "rotate", -17),
        ("ignore", "rotate", 0),
        ("repeat", "amount", 64),
    ):
        node = nodes[key]
        assert isinstance(node, GraphNode)
        assert node.inputs[field] == expected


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


def test_first_party_replacement_rules_fit_wire_size_limit() -> None:
    oversized: list[str] = []
    for path in sorted(Path("packages").glob("dinkster-nodes-*/dinkster-pack.toml")):
        manifest = load_manifest(path)
        nodes = resolve_entry(manifest.nodes_entry)
        assert isinstance(nodes, (list, tuple))
        for node in nodes:
            assert isinstance(node, type) and issubclass(node, Node)
            schema = node.schema()
            for rule in schema.replacements:
                encoded_bytes = len(json.dumps(rule_to_wire(rule)))
                if encoded_bytes > 200_000:
                    oversized.append(
                        f"{rule.from_type} -> {schema.node_type} ({encoded_bytes} bytes)"
                    )
    assert not oversized, "Replacement rules over 200,000 bytes:\n" + "\n".join(oversized)


@pytest.mark.parametrize(
    "document_path", sorted(Path("packages").glob("dinkster-nodes-*/templates/*.json"))
)
def test_template_workflows_use_offered_node_types(document_path: Path) -> None:
    offered = set()
    for path in Path("packages").glob("dinkster-nodes-*/dinkster-pack.toml"):
        nodes = resolve_entry(load_manifest(path).nodes_entry)
        assert isinstance(nodes, (list, tuple))
        offered.update(node.schema().node_type for node in nodes)
    document = json.loads(document_path.read_text())
    used = {
        node["type"]
        for graph in document["graphs"].values()
        for node in graph["nodes"].values()
        if node["type"] not in {f"#{name}" for name in document["graphs"]}
    }
    assert used and used <= offered, sorted(used - offered)
