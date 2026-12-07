"""The comparison CLI rejects interface drift without alias matching."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


def _no_differences(tmp_path: Path) -> Path:
    """An empty written list, for a reference that lacks the listed ComfyUI classes."""
    path = tmp_path / "differences.json"
    path.write_text(json.dumps({"differences": [], "known": []}))
    return path


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("observed", [True, False])
def test_census_reads_seed_and_pin_metadata_in_published_and_current_wires(
    legacy: bool, observed: bool
) -> None:
    from tools.compare_nodes import compare_registry

    reference = {
        "nodes": [
            {
                "class_name": "Example",
                "input_types": {
                    "required": {
                        "seed": ["INT", {"control_after_generate": "fixed", "forceInput": True}]
                    }
                },
                "return_types": [],
            }
        ]
    }
    row = {
        "id": "seed",
        "type": {"kind": "concrete", "types": ["INT"]},
        "required": True,
        "forceInput" if legacy else "pinFirst": observed,
        "widget": {
            "type": "NUMBER",
            "controlAfterGenerate" if legacy else "afterRun": "fixed" if observed else "randomize",
        },
    }
    schema = {
        "nodeType": "Example",
        "schemaVersion": 1 if legacy else 2,
        **(
            {"interface": [{"role": "input", **row}]}
            if legacy
            else {"body": [{"kind": "input", **row}]}
        ),
    }
    result = compare_registry(reference, {"nodes": {"Example": schema}})
    assert result["passed"] is observed
    assert result["counts"] == {"identical" if observed else "differs": 1}


def _pack_registry(source: str, schema: dict[str, Any]) -> dict[str, Any]:
    from dinkster_schema import schema_to_wire
    from dinkster_workers import load_manifest
    from dinkster_workers.manifest import resolve_entry

    for path in Path("packages").glob("dinkster-nodes-*/dinkster-pack.toml"):
        manifest = load_manifest(path)
        nodes = resolve_entry(manifest.nodes_entry)
        assert isinstance(nodes, (list, tuple))
        for node in nodes:
            authored = node.schema()
            if any(rule.from_type == source for rule in authored.replacements):
                declared = schema_to_wire(authored)
                schema.update(
                    nodeType=declared["nodeType"],
                    pack=manifest.name,
                    replacements=declared["replacements"],
                )
                schema["displayName"] = schema.get("displayName") or source
                return {"nodes": {schema["nodeType"]: schema}}
    return {"nodes": {schema["nodeType"]: schema}}


@pytest.mark.parametrize(
    ("widget", "file_input", "passed"),
    [
        ({"type": "COMBO", "editableOptions": True}, False, True),
        ({"type": "COMBO"}, False, False),
        ({"type": "COMBO", "editableOptions": 1}, False, False),
        ({"type": "COMBO", "options": []}, False, True),
        ({"type": "COMBO", "editableOptions": True, "options": ["actual"]}, False, False),
        (
            {"type": "COMBO", "editableOptions": True, "remote": {"route": "/api/choices"}},
            False,
            False,
        ),
        ({"type": "ASSET", "editableOptions": True}, False, False),
        ({"type": "ASSET", "editableOptions": True}, True, True),
    ],
)
def test_empty_editable_combo_options_preserve_other_choice_contracts(
    widget: dict[str, Any], file_input: bool, passed: bool
) -> None:
    from tools.compare_nodes import compare_registry

    reference = {
        "nodes": [
            {
                "class_name": "Example",
                "input_types": {
                    "required": {"choice": ["COMBO", {"options": [], "file_input": file_input}]}
                },
                "return_types": [],
            }
        ]
    }
    native = {
        "nodeType": "Example",
        "interface": [
            {
                "role": "input",
                "id": "choice",
                "type": {"kind": "concrete", "types": ["COMBO"]},
                "widget": widget,
            }
        ],
    }
    result = compare_registry(reference, {"nodes": {"Example": native}})
    assert result["passed"] is passed
    assert result["rows"][0]["status"] == ("identical" if passed else "differs")


@pytest.mark.parametrize(
    "name,parameter,baseline,observed,passed",
    [
        (
            "ModelAttentionBackend",
            "attention",
            ["pytorch attention"],
            ["pytorch attention", "comfy kitchen attention"],
            True,
        ),
        (
            "ModelAttentionBackend",
            "attention",
            ["pytorch attention"],
            ["comfy kitchen attention"],
            False,
        ),
        (
            "ModelAttentionBackend",
            "attention",
            ["pytorch attention", "comfy kitchen attention"],
            ["pytorch attention"],
            False,
        ),
        ("ModelAttentionBackend", "attention", ["pytorch attention"], ["pytorch attention"], False),
        (
            "ModelAttentionBackend",
            "attention",
            ["pytorch attention"],
            ["pytorch attention", "unknown"],
            False,
        ),
        (
            "SelectModelDevice",
            "device",
            ["default", "cpu"],
            ["default", "cpu", "gpu:0", "gpu:2"],
            True,
        ),
        ("SelectModelDevice", "device", ["default", "cpu"], ["default", "cpu", "gpu:x"], False),
        ("SelectVAEDevice", "device", ["default"], ["default", "cpu", "gpu:0"], False),
    ],
)
def test_environment_options_remain_conditional_without_hiding_static_drift(
    name: str, parameter: str, baseline: list[str], observed: list[str], passed: bool
) -> None:
    from dinkster_schema import ComboWidget, Input, NodeSchema, TypeExpr, schema_to_wire

    from tools.compare_nodes import compare_registry
    from tools.dump_comfy_nodes import annotate_environment_options

    inputs: dict[str, Any] = {"required": {parameter: [baseline]}}
    annotate_environment_options(name, inputs)
    declaration = inputs["required"][parameter][1]
    assert declaration["possible_options"][0]["condition"]
    assert declaration["baseline_options"] == baseline
    native = schema_to_wire(
        NodeSchema(
            node_type=name,
            body=(
                Input(parameter, TypeExpr.concrete("COMBO"), widget=ComboWidget(tuple(observed))),
            ),
        )
    )
    result = compare_registry(
        {"nodes": [{"class_name": name, "input_types": inputs, "return_types": []}]},
        _pack_registry(name, native),
    )
    assert result["passed"] is passed
    assert result["rows"][0]["status"] == ("conditional" if passed else "differs")
    assert result["eligible_node_count"] == 1
    assert result["conditional_options"] == {name: {parameter: declaration}}


def test_environment_remote_choices_still_require_same_default() -> None:
    from dinkster_schema import ComboWidget, Input, NodeSchema, TypeExpr, schema_to_wire

    from tools.compare_nodes import compare_registry
    from tools.dump_comfy_nodes import annotate_environment_options

    inputs: dict[str, Any] = {"required": {"device": [["default", "cpu", "gpu:0", "gpu:1"]]}}
    annotate_environment_options("SelectModelDevice", inputs)
    reference = {"nodes": [{"class_name": "SelectModelDevice", "input_types": inputs}]}
    schema = schema_to_wire(
        NodeSchema(
            node_type="SelectModelDevice",
            body=(
                Input(
                    "device",
                    TypeExpr.concrete("COMBO"),
                    default="default",
                    widget=ComboWidget(("default", "cpu"), remote_route="/api/choices/devices.gpu"),
                ),
            ),
        )
    )
    registry = _pack_registry("SelectModelDevice", schema)
    result = compare_registry(reference, registry)
    assert result["passed"] and result["counts"] == {"conditional": 1}
    body = schema["body"]
    assert isinstance(body, list)
    body[0]["default"] = "cpu"
    assert not compare_registry(reference, registry)["passed"]


@pytest.mark.parametrize(
    "declaration",
    [
        [{"value": "cpu", "condition": "anything"}],
        [{"pattern": ".*", "condition": "anything"}],
        ["bad"],
    ],
)
def test_conditional_metadata_cannot_remove_static_choices(declaration: object) -> None:
    from tools.compare_nodes import compare_registry

    result = compare_registry(
        {
            "nodes": [
                {
                    "class_name": "SelectModelDevice",
                    "input_types": {
                        "required": {
                            "device": [["default", "cpu"], {"conditional_options": declaration}]
                        }
                    },
                }
            ]
        },
        _pack_registry(
            "SelectModelDevice",
            {
                "nodeType": "SelectModelDevice",
                "interface": [
                    {
                        "role": "input",
                        "id": "device",
                        "type": {"kind": "concrete", "types": ["COMBO"]},
                        "widget": {"type": "COMBO", "options": ["default"]},
                    }
                ],
            },
        ),
    )
    assert not result["passed"]
    assert "invalid conditional option declaration" in result["rows"][0]["differences"]


@pytest.mark.parametrize("status", ["differs", "absent", "excluded"])
@pytest.mark.parametrize(
    "inputs,message",
    [
        ({"required": {"device": [["default", "cpu"], None]}}, "input options must be an object"),
        ("invalid", "reference input schema unavailable"),
        ({"required": "invalid"}, "input group must be an object"),
    ],
)
def test_malformed_reference_options_are_reported_without_crashing(
    status: str, inputs: object, message: str
) -> None:
    from tools.compare_nodes import compare_registry

    result = compare_registry(
        {
            "nodes": [
                {
                    "class_name": "SelectModelDevice",
                    "api_node": status == "excluded",
                    "input_types": inputs,
                }
            ]
        },
        {"nodes": {}}
        if status == "absent"
        else _pack_registry(
            "SelectModelDevice", {"nodeType": "SelectModelDevice", "interface": []}
        ),
    )
    assert result["rows"][0]["status"] == status
    assert result["conditional_options"] == {}
    if status == "differs":
        assert message in result["rows"][0]["differences"]
    assert result["passed"] is (status == "excluded")


def test_failed_reference_import_cannot_pass_an_incomplete_census() -> None:
    from tools.compare_nodes import compare_registry

    result = compare_registry(
        {
            "nodes": [{"class_name": "PresentNode", "input_types": {}}],
            "environment": {"device_policy": "cpu", "torch_version": "2.14.1+cpu"},
            "builtin_import_failures": ["nodes_glsl.py"],
        },
        {"nodes": {"PresentNode": {"nodeType": "PresentNode", "interface": []}}},
    )
    assert not result["passed"]
    assert result["registry_errors"] == ["reference builtin imports failed: nodes_glsl.py"]
    assert result["reference_environment"] == {
        "device_policy": "cpu",
        "torch_version": "2.14.1+cpu",
    }


@pytest.mark.parametrize("upload", ["image_upload", "audio_upload", "video_upload", "file_upload"])
def test_reference_upload_choices_are_file_inputs(upload: str) -> None:
    from tools.dump_comfy_nodes import annotate_files

    assert annotate_files({"required": {"file": (["none"], {upload: True})}}) == {
        "required": {"file": [["none"], {upload: True, "file_input": True}]}
    }
    assert annotate_files({"required": {"mode": (["none"], {})}}) == {
        "required": {"mode": [["none"], {}]}
    }


@pytest.mark.parametrize(
    "source,excluded",
    [
        ("comfy_extras/nodes_train.py", True),
        ("comfy_extras/nodes_dataset.py", True),
        ("custom_nodes/nodes_train.py", False),
        ("nodes.py", False),
    ],
)
def test_cli_training_exclusion_keeps_deletion_errors(
    tmp_path: Path, source: str, excluded: bool
) -> None:
    reference = tmp_path / "reference.json"
    registry = tmp_path / "registry.json"
    csv_output = tmp_path / "comparison.csv"
    summary_output = tmp_path / "summary.json"
    reference.write_text(
        json.dumps(
            {
                "nodes": [
                    {"class_name": "LoraModelLoader", "file": source, "input_types": {}},
                    {"class_name": "OrdinaryNode", "file": "nodes.py", "input_types": {}},
                    {"class_name": "ApiNode", "api_node": True},
                ]
            }
        )
    )
    served = {
        name: {"nodeType": name, "interface": []}
        for name in ("LoraModelLoader", "OrdinaryNode", "NativeOnly")
    }
    for present in (True, False):
        if not present:
            del served["LoraModelLoader"]
        registry.write_text(json.dumps({"nodes": served}))
        result = subprocess.run(
            [
                sys.executable,
                "tools/compare_nodes.py",
                str(reference),
                str(registry),
                str(csv_output),
                str(summary_output),
                "--differences",
                str(_no_differences(tmp_path)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.stderr == ""
        summary = json.loads(summary_output.read_text())
        assert summary["eligible_node_count"] == (1 if excluded else 2)
        assert summary["passed"] is (not present if excluded else present)
        assert result.returncode == (0 if summary["passed"] else 1)
        assert summary["registry_errors"] == (
            ["excluded training-origin node remains registered: LoraModelLoader"]
            if excluded and present
            else []
        )
        with csv_output.open() as handle:
            rows = {row["class_name"]: row for row in csv.DictReader(handle)}
        assert rows["LoraModelLoader"]["status"] == (
            "excluded" if excluded else "identical" if present else "absent"
        )
        assert rows["LoraModelLoader"]["exclusion"] == ("training-origin node" if excluded else "")
        assert rows["ApiNode"]["status"] == "excluded"
        assert rows["NativeOnly"]["status"] == "Dinkster-only"


@pytest.mark.parametrize(
    "name", ["SaveExample", "CLIPSave", "VAESave", "CheckpointSave", "ModelSave"]
)
@pytest.mark.parametrize(
    "output_node,prefix_type", [(True, "STRING"), (False, "STRING"), (True, "INT")]
)
@pytest.mark.parametrize("input_is_list", [False, True])
@pytest.mark.parametrize("beside_prefix", [False, True])
def test_save_mount_admission_uses_source_output_contract(
    name: str, output_node: bool, prefix_type: str, input_is_list: bool, beside_prefix: bool
) -> None:
    from dinkster_schema import Input, MountWidget, NodeSchema, Row, TypeExpr, schema_to_wire

    from tools.compare_nodes import compare_registry

    reference = {
        "nodes": [
            {
                "class_name": name,
                "output_node": output_node,
                "input_is_list": input_is_list,
                "input_types": {"required": {"filename_prefix": [prefix_type], "quality": ["INT"]}},
                "return_types": [],
            }
        ]
    }
    prefix = Input(
        "filename_prefix",
        TypeExpr.list_of(TypeExpr.concrete(prefix_type))
        if input_is_list
        else TypeExpr.concrete(prefix_type),
    )
    mount = Input(
        "mount", TypeExpr.concrete("STRING"), required=False, default=None, widget=MountWidget()
    )
    quality = Input("quality", TypeExpr.concrete("INT"))
    native = schema_to_wire(
        NodeSchema(
            node_type=name,
            output_node=output_node,
            # A body places mount beside filename_prefix, ahead of later rows.
            body=(Row((prefix, mount)), quality) if beside_prefix else (prefix, quality, mount),
        )
    )
    result = compare_registry(reference, _pack_registry(name, native))
    assert result["passed"] is (output_node and prefix_type == "STRING" and not input_is_list)
    if not result["passed"]:
        assert "inputs" in result["rows"][0]["differences"]


def test_reference_file_arguments_follow_declared_execution_source(tmp_path: Path) -> None:
    import importlib.util

    from tools.dump_comfy_nodes import annotated_file_arguments, directory_file_inputs

    source = tmp_path / "source_nodes.py"
    source.write_text("""
class LoadExample:
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        files = [f for f in os.listdir(input_dir) if f.endswith(".latent")]
        ordered = sorted(files)
        return {"required": {"latent": [ordered], "mode": [["fixed", "random"]]}}

    def load(self, latent, mode):
        path = folder_paths.get_annotated_filepath(latent)
        other = different_owner.get_annotated_filepath(mode)
        fixed = folder_paths.get_annotated_filepath("constant.latent")
        local = "local.latent"
        ignored = folder_paths.get_annotated_filepath(local)
        return path, other, fixed, ignored

    def validate(self, mode):
        return folder_paths.get_annotated_filepath(mode)

class NonFile:
    FUNCTION = "run"

    def run(self, mode):
        return mode

class V3File:
    FUNCTION = "EXECUTE_NORMALIZED"

    @classmethod
    def GET_SCHEMA(cls):
        raise AssertionError("source inspection must not execute schemas")

    @classmethod
    def EXECUTE_NORMALIZED(cls, **kwargs):
        return cls.execute(**kwargs)

    @classmethod
    def execute(cls, filename, optional_filename, category, mode):
        path = folder_paths.get_full_path_or_raise(category, filename)
        optional = folder_paths.get_full_path("models", optional_filename)
        other = different_owner.get_full_path_or_raise("models", mode)
        fixed = folder_paths.get_full_path_or_raise("models", "constant.bin")
        local = "local.bin"
        ignored = folder_paths.get_full_path_or_raise("models", local)
        return path, optional, other, fixed, ignored

    @classmethod
    def validate(cls, mode):
        return folder_paths.get_full_path_or_raise("models", mode)
""")
    spec = importlib.util.spec_from_file_location("source_nodes", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert annotated_file_arguments(module.LoadExample) == {"latent"}
    assert annotated_file_arguments(module.NonFile) == set()
    assert annotated_file_arguments(module.V3File) == {"filename", "optional_filename"}
    assert directory_file_inputs(module.LoadExample) == {"latent"}
    assert directory_file_inputs(module.NonFile) == set()


def test_comparison_cli(tmp_path: Path) -> None:
    from dinkster_schema import Input, NodeSchema, StringWidget, TypeExpr, schema_to_wire

    wire = schema_to_wire(
        NodeSchema(
            node_type="SaveExample",
            body=(
                Input(
                    "mount",
                    TypeExpr.concrete("STRING"),
                    required=False,
                    default=None,
                    widget=StringWidget(multiline=False),
                ),
            ),
        )
    )
    entry = json.loads(json.dumps(wire))["body"][0]
    assert "default" not in entry
    # The hand-written native entry uses the flat interface form.
    mount = {"role": "input", **{key: value for key, value in entry.items() if key != "kind"}}
    reference = {
        "nodes": [
            {
                "class_name": "SaveExample",
                "file": "nodes.py",
                "category": "image",
                "display_name": "Save Example",
                "output_node": True,
                "input_types": {
                    "required": {
                        "filename_prefix": ["STRING", {"default": "Example"}],
                        "quality": [["fast", "best"], {"default": "best"}],
                    }
                },
                "return_types": ["IMAGE", "MASK"],
                "return_names": ["image", "mask"],
            },
            {"class_name": "ApiExample", "api_node": True},
        ]
    }
    native = {
        "nodeType": "SaveExample",
        "category": "image",
        "displayName": "Save Example",
        "outputNode": True,
        "interface": [
            {
                "role": "input",
                "id": "filename_prefix",
                "required": True,
                "type": {"kind": "concrete", "types": ["STRING"]},
                "default": "Example",
            },
            {
                "role": "input",
                "id": "quality",
                "required": True,
                "type": {"kind": "concrete", "types": ["COMBO"]},
                "default": "best",
                "widget": {
                    "type": "COMBO",
                    "options": [
                        {"value": "fast", "label": "Quick"},
                        "best",
                    ],
                },
            },
            mount,
            {"role": "output", "id": "image", "type": {"kind": "concrete", "types": ["IMAGE"]}},
            {"role": "output", "id": "mask", "type": {"kind": "concrete", "types": ["MASK"]}},
        ],
    }
    source = tmp_path / "reference.json"
    source.write_text(json.dumps(reference))
    registry = tmp_path / "registry.json"
    csv_path = tmp_path / "comparison.csv"
    summary_path = tmp_path / "summary.json"

    def run(schema: dict) -> tuple[int, dict, list[dict]]:
        registry.write_text(json.dumps({"nodes": {"SaveExample": schema}}))
        result = subprocess.run(
            [
                sys.executable,
                "tools/compare_nodes.py",
                str(source),
                str(registry),
                str(csv_path),
                str(summary_path),
                "--differences",
                str(_no_differences(tmp_path)),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.stderr == ""
        with csv_path.open() as handle:
            rows = list(csv.DictReader(handle))
        return result.returncode, json.loads(summary_path.read_text()), rows

    code, summary, rows = run(native)
    assert code == 0
    assert summary["counts"] == {"identical": 1, "excluded": 1}
    assert [row["status"] for row in rows] == ["identical", "excluded"]

    native["interface"][2]["default"] = None
    assert run(native)[0] == 0
    del native["interface"][0]["default"]
    code, _, rows = run(native)
    assert code == 1 and "inputs[0].default" in rows[0]["differences"]
    native["interface"][0]["default"] = "Example"
    native["interface"][0]["widget"] = {"type": "STRING", "multiline": False}
    code, _, rows = run(native)
    assert code == 1 and "inputs[0].multiline" in rows[0]["differences"]
    del native["interface"][0]["widget"]

    native["interface"][1]["widget"]["options"].reverse()
    code, summary, rows = run(native)
    assert code == 1 and summary["counts"]["differs"] == 1
    assert "options[0]" in rows[0]["differences"]

    native["interface"][1]["widget"] = {"type": "ASSET"}
    code, _, rows = run(native)
    assert code == 1
    assert "asset picker on a non-file input" in rows[0]["differences"]

    native["nodeType"] = "dinkster.SaveExample"
    code, summary, _ = run(native)
    assert code == 1
    assert summary["registry_errors"]

    registry.write_text('{"nodes": {}, "nodes": {}}')
    duplicate = subprocess.run(
        [
            sys.executable,
            "tools/compare_nodes.py",
            str(source),
            str(registry),
            str(csv_path),
            str(summary_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert duplicate.returncode != 0
    assert "duplicate JSON key: nodes" in duplicate.stderr


@pytest.mark.parametrize(
    "field,value",
    [
        ("required", True),
        ("default", "output"),
        ("default", "another-grant"),
        ("default", 0),
        ("default", False),
        ("type", {"kind": "concrete", "types": ["INT"]}),
        ("widget", {"type": "STRING", "multiline": True}),
        ("widget", {"type": "STRING", "multiline": 0}),
        ("widget", {"type": "STRING", "min": 0}),
    ],
)
def test_save_mount_is_not_an_arbitrary_extra_input(field: str, value: object) -> None:
    from tools.compare_nodes import compare_registry

    mount = {
        "role": "input",
        "id": "mount",
        "required": False,
        "default": None,
        "type": {"kind": "concrete", "types": ["STRING"]},
    }
    mount[field] = value
    reference = {
        "nodes": [
            {
                "class_name": "SaveExample",
                "output_node": True,
                "input_types": {"required": {"filename_prefix": ["STRING"]}},
                "return_types": [],
            }
        ]
    }
    registry = {
        "nodes": {
            "SaveExample": {
                "nodeType": "SaveExample",
                "outputNode": True,
                "interface": [
                    {
                        "role": "input",
                        "id": "filename_prefix",
                        "required": True,
                        "type": {"kind": "concrete", "types": ["STRING"]},
                    },
                    mount,
                ],
            }
        }
    }
    summary = compare_registry(reference, registry)
    assert not summary["passed"]
    assert "mount" in summary["rows"][0]["differences"]


@pytest.mark.parametrize("list_inputs", [False, True])
@pytest.mark.parametrize(
    ("reference_type", "native_type"),
    [("COMBO", "COMBO"), ("COMBO", "ASSET"), ("STRING", "ASSET")],
)
def test_exact_ids_and_file_widget_exemption(
    list_inputs: bool, native_type: str, reference_type: str
) -> None:
    from tools.compare_nodes import compare_registry

    reference = {
        "nodes": [
            {
                "class_name": "LoadExample",
                "file_inputs": ["file"],
                "input_is_list": list_inputs,
                "input_types": {
                    "required": {
                        "file": [["original.safetensors"]]
                        if reference_type == "COMBO"
                        else ["STRING", {"default": "original.safetensors"}]
                    }
                },
                "return_types": ["MODEL"],
                "return_names": ["model"],
                "output_is_list": [True],
            }
        ]
    }
    schema = {
        "nodeType": "LoadExample",
        "interface": [
            {
                "role": "input",
                "id": "file",
                "required": True,
                "type": {"kind": "concrete", "types": [native_type]},
                "widget": {"type": "ASSET"},
            },
            {
                "role": "output",
                "id": "model",
                "type": {"kind": "concrete", "types": ["MODEL"]},
            },
        ],
    }
    registry = {"nodes": {"LoadExample": schema, "Extra": {"nodeType": "Extra", "interface": []}}}
    summary = compare_registry(reference, registry)
    if reference_type == "STRING":
        assert not summary["passed"]
        assert summary["counts"] == {"differs": 1, "Dinkster-only": 1}
        return
    assert summary["passed"]
    assert summary["counts"] == {"identical": 1, "Dinkster-only": 1}

    original_spec = reference["nodes"][0]["input_types"]["required"]["file"]
    reference["nodes"][0]["input_types"]["required"]["file"] = ["FLOAT"]
    assert not compare_registry(reference, registry)["passed"]
    reference["nodes"][0]["input_types"]["required"]["file"] = original_spec
    file_input = schema["interface"][0]
    reference["nodes"][0]["file_inputs"] = []
    assert not compare_registry(reference, registry)["passed"]
    reference["nodes"][0]["file_inputs"] = ["file"]
    if native_type == "ASSET":
        from dinkster_schema import AssetWidget, Input, NodeSchema, TypeExpr, schema_to_wire

        wire = schema_to_wire(
            NodeSchema(
                node_type="LoadExample",
                body=(
                    Input(
                        "file",
                        TypeExpr.concrete("ASSET"),
                        widget=AssetWidget(kind="model/lora", accept=("application/octet-stream",)),
                    ),
                ),
            )
        )
        body = wire["body"]
        assert isinstance(body, list)
        assert isinstance(body[0], dict)
        # The hand-written registry entry uses the flat interface form.
        file_input = {"role": "input", **{k: v for k, v in body[0].items() if k != "kind"}}
        schema["interface"][0] = file_input
        assert compare_registry(reference, registry)["passed"]
        widget = file_input.pop("widget")
        assert not compare_registry(reference, registry)["passed"]
        file_input["widget"] = widget
    file_input["id"] = "renamed"
    assert not compare_registry(reference, registry)["passed"]
    file_input["id"] = "file"
    file_input["type"] = {
        "kind": "concrete",
        "types": ["STRING" if reference_type == "COMBO" else "COMBO"],
    }
    assert not compare_registry(reference, registry)["passed"]
    file_input["type"] = {"kind": "concrete", "types": [native_type]}
    file_input["required"] = False
    assert not compare_registry(reference, registry)["passed"]
    file_input["required"] = True
    file_input["type"] = {"kind": "list", "element": file_input["type"]}
    assert compare_registry(reference, registry)["passed"] is list_inputs
    original_spec = reference["nodes"][0]["input_types"]["required"]["file"]
    reference["nodes"][0]["input_types"]["required"]["file"] = [{"list": reference_type}]
    assert compare_registry(reference, registry)["passed"]
    reference["nodes"][0]["input_types"]["required"]["file"] = original_spec
    file_input["type"] = {"kind": "concrete", "types": [native_type]}
    file_input["default"] = "another-mount/file.safetensors"
    assert compare_registry(reference, registry)["passed"]
    file_input.pop("default")

    schema["interface"][1]["type"] = {
        "kind": "list",
        "element": {"kind": "concrete", "types": ["MODEL"]},
    }
    assert compare_registry(reference, registry)["passed"]
    reference["nodes"][0]["output_is_list"] = [False]
    assert not compare_registry(reference, registry)["passed"]

    del registry["nodes"]["LoadExample"]
    registry["nodes"]["Extra"]["aliases"] = ["LoadExample"]
    summary = compare_registry(reference, registry)
    assert not summary["passed"]
    assert summary["counts"] == {"absent": 1, "Dinkster-only": 1}


@pytest.fixture
def example_contract() -> tuple[dict, dict]:
    return (
        {
            "class_name": "Example",
            "input_types": {"required": {"value": ["INT"]}},
            "return_types": ["INT", "FLOAT"],
            "return_names": None,
        },
        {
            "nodeType": "Example",
            "interface": [
                {"role": "input", "id": "value", "type": {"kind": "concrete", "types": ["INT"]}},
                {"role": "output", "id": "first", "type": {"kind": "concrete", "types": ["INT"]}},
                {
                    "role": "output",
                    "id": "second",
                    "type": {"kind": "concrete", "types": ["FLOAT"]},
                },
            ],
        },
    )


def test_v3_input_order_preserves_interleaved_optional_inputs() -> None:
    from tools.compare_nodes import compare

    reference = {
        "class_name": "Example",
        "is_v3": True,
        "v3_inputs": [{"id": name} for name in ("first", "optional", "last")],
        "input_types": {
            "required": {"first": ["INT"], "last": ["FLOAT"]},
            "optional": {"optional": ["STRING"]},
        },
    }
    native = {
        "nodeType": "Example",
        "interface": [
            {
                "role": "input",
                "id": name,
                "required": required,
                "type": {"kind": "concrete", "types": [kind]},
            }
            for name, required, kind in (
                ("first", True, "INT"),
                ("optional", False, "STRING"),
                ("last", True, "FLOAT"),
            )
        ],
    }
    assert compare(reference, native) == []
    native["interface"][1:] = reversed(native["interface"][1:])
    assert compare(reference, native)
    del reference["is_v3"]
    del reference["v3_inputs"]
    assert compare(reference, native) == []
    native["interface"][0], native["interface"][1] = (
        native["interface"][1],
        native["interface"][0],
    )
    assert compare(reference, native)


def test_advanced_section_rows_match_the_reference_position_only() -> None:
    from tools.compare_nodes import compare

    reference = {
        "class_name": "Example",
        "is_v3": True,
        "v3_inputs": [{"id": name} for name in ("first", "tuned", "last")],
        "input_types": {"required": {"first": ["INT"], "tuned": ["FLOAT"], "last": ["STRING"]}},
    }

    def field(name: str, kind: str) -> dict[str, Any]:
        return {"kind": "input", "id": name, "type": {"kind": "concrete", "types": [kind]}}

    native = {
        "nodeType": "Example",
        "body": [
            field("first", "INT"),
            field("last", "STRING"),
            {"kind": "section", "id": "advanced", "rows": [field("tuned", "FLOAT")]},
        ],
    }
    assert compare(reference, native) == []
    # Only an advanced row moves back; other rows out of order are still a difference.
    native["body"][:2] = reversed(native["body"][:2])
    assert compare(reference, native)
    native["body"][:2] = reversed(native["body"][:2])
    native["body"][2]["id"] = "more"
    assert compare(reference, native)


def test_inner_use_overrides_a_row_inside_a_shared_choice_option() -> None:
    from dinkster_schema import (
        Choice,
        Input,
        NodeSchema,
        NumberWidget,
        Option,
        TypeExpr,
        Use,
        schema_to_wire,
    )

    from tools.compare_nodes import compare

    def encoding(default: float, maximum: float) -> list[Any]:
        crf = ["FLOAT", {"default": default, "min": 0.0, "max": maximum, "step": 1.0}]
        options = [{"key": "re-encode", "inputs": {"required": {"crf": crf}}}]
        return ["COMFY_DYNAMICCOMBO_V3", {"options": options}]

    reference = {
        "class_name": "Example",
        "input_types": {
            "required": {
                "codec": [
                    "COMFY_DYNAMICCOMBO_V3",
                    {
                        "options": [
                            {"key": key, "inputs": {"required": {"encoding": encoding(*limits)}}}
                            for key, limits in (("h264", (18.0, 51.0)), ("av1", (24.0, 63.0)))
                        ]
                    },
                ]
            }
        },
    }

    def native(av1_default: float) -> dict[str, Any]:
        crf = Input(
            "crf",
            TypeExpr.concrete("FLOAT"),
            default=18.0,
            widget=NumberWidget(min=0, max=51, step=1),
        )
        av1_crf = Use("crf", default=av1_default, widget=NumberWidget(min=0, max=63, step=1))
        shared = Choice("encoding", options=(Option("re-encode", rows=(crf,)),))
        codec = Choice(
            "codec",
            options=(
                Option("h264", rows=(Use("encoding"),)),
                Option("av1", rows=(Use("encoding", inside=(av1_crf,)),)),
            ),
            shared=(shared,),
        )
        return schema_to_wire(NodeSchema(node_type="Example", body=(codec,)))

    # The av1 place reaches into the shared encoding's option to change crf's limits.
    assert compare(reference, native(24.0)) == []
    assert any("24.0 vs 25.0" in item for item in compare(reference, native(25.0)))


@pytest.mark.parametrize("order", [None, [], [{"id": "other"}], [{"id": "value"}] * 2])
def test_v3_input_order_requires_exact_membership(
    example_contract: tuple[dict, dict], order: list[dict] | None
) -> None:
    from tools.compare_nodes import compare

    reference, native = example_contract
    reference.update(is_v3=True, v3_inputs=order)
    assert compare(reference, native)


def test_hidden_inputs_do_not_hide_public_input_drift(example_contract: tuple[dict, dict]) -> None:
    from tools.compare_nodes import compare

    reference, native = example_contract
    reference["input_types"]["hidden"] = {"dynprompt": ["DYNPROMPT"]}
    native["interface"].insert(
        0,
        {
            "role": "input",
            "id": "execution_context",
            "hidden": True,
            "type": {"kind": "wildcard"},
        },
    )
    assert compare(reference, native) == []
    native["interface"][1]["id"] = "renamed"
    assert any("name" in difference for difference in compare(reference, native))


@pytest.mark.parametrize("nesting", ["direct", "dynamicCombo", "inputFamily"])
def test_hidden_public_declarations_compare_values_and_visibility(nesting: str) -> None:
    from copy import deepcopy

    from tools.compare_nodes import compare

    groups = {
        "optional": {"codec": [["auto", "h264", "av1"], {"default": "auto", "hidden": True}]},
        "hidden": {"prompt": "PROMPT"},
    }
    codec = {
        "role": "input",
        "id": "codec",
        "type": {"kind": "concrete", "types": ["COMBO"]},
        "required": False,
        "hidden": True,
        "default": "auto",
        "widget": {"type": "COMBO", "options": ["auto", "h264", "av1"]},
    }
    interface = [codec]
    if nesting == "dynamicCombo":
        groups = {
            "required": {
                "format": [
                    "COMFY_DYNAMICCOMBO_V3",
                    {"options": [{"key": "mp4", "inputs": groups}]},
                ]
            }
        }
        interface = [
            {"role": "dynamicCombo", "id": "format", "options": [{"key": "mp4", "inputs": [codec]}]}
        ]
    elif nesting == "inputFamily":
        groups = {
            "required": {
                "codecs": [
                    "COMFY_DYNAMICGROUP_V3",
                    {"template": groups, "min": 1, "max": 3},
                ]
            }
        }
        interface = [
            {
                "role": "inputFamily",
                "id": "codecs",
                "template": [codec],
                "minMembers": 1,
                "maxMembers": 3,
            }
        ]
    reference = {"class_name": "HiddenChoice", "input_types": groups, "return_types": []}
    native = {"nodeType": "HiddenChoice", "interface": interface}
    assert compare(reference, native) == []
    for key, value in (
        ("hidden", False),
        ("required", True),
        ("default", "h264"),
        ("type", {"kind": "concrete", "types": ["STRING"]}),
        ("widget", {"type": "COMBO", "options": ["auto", "h264"]}),
    ):
        previous = deepcopy(codec[key])
        codec[key] = value
        assert compare(reference, native), key
        codec[key] = previous
    codec["hidden"] = False
    if nesting == "direct":
        groups["optional"]["codec"][1]["hidden"] = False
        assert compare(reference, native) == []


def test_hidden_family_members_do_not_create_public_inputs(
    example_contract: tuple[dict, dict],
) -> None:
    from tools.compare_nodes import compare

    reference, native = example_contract
    family = {
        "role": "inputFamily",
        "id": "dependencies",
        "template": [
            {"role": "input", "id": "dependency", "hidden": True, "type": {"kind": "wildcard"}}
        ],
    }
    native["interface"].append(family)
    assert compare(reference, native) == []
    family["template"][0]["hidden"] = False
    assert any("inputs: length" in difference for difference in compare(reference, native))


def test_unnamed_outputs_still_compare_type_position_and_explicit_names(
    example_contract: tuple[dict, dict],
) -> None:
    from tools.compare_nodes import compare

    reference, native = example_contract
    assert compare(reference, native) == []
    native["interface"][1:3] = reversed(native["interface"][1:3])
    assert any("outputs[0].type" in difference for difference in compare(reference, native))
    native["interface"][1:3] = reversed(native["interface"][1:3])
    reference["return_names"] = ["INT", "FLOAT"]
    assert any("outputs[0].name" in difference for difference in compare(reference, native))


def test_v3_schema_dump_preserves_only_declared_names(
    example_contract: tuple[dict, dict],
) -> None:
    from tools.compare_nodes import compare
    from tools.dump_comfy_nodes import v3_contract

    reference, native = example_contract
    schema = SimpleNamespace(
        display_name="Model Attention Backend",
        category="model/patch/wan",
        inputs=[SimpleNamespace(id="value")],
        is_input_list=False,
        is_output_node=False,
        is_api_node=False,
        outputs=[
            SimpleNamespace(display_name=None, io_type="INT", is_output_list=False),
            SimpleNamespace(display_name="second", io_type="FLOAT", is_output_list=False),
        ],
    )
    reference["category"] = "model/patch"
    reference["return_types"] = ["WRONG"]
    reference["output_is_list"] = [True]
    reference.update(v3_contract(schema))
    assert reference["category"] == "model/patch/wan"
    native["category"] = "model/patch/wan"
    assert reference["display_name"] == "Model Attention Backend"
    native["displayName"] = "Model Attention Backend"
    assert reference["return_names"] == [None, "second"]
    assert reference["v3_inputs"] == [{"id": "value"}]
    assert reference["return_types"] == ["INT", "FLOAT"]
    assert reference["output_is_list"] == [False, False]
    assert compare(reference, native) == []
    native["interface"][1]["id"] = "another_unnamed_output"
    assert compare(reference, native) == []
    native["interface"][2]["id"] = "renamed"
    assert any("outputs[1].name" in difference for difference in compare(reference, native))
    schema.display_name = None
    assert "display_name" not in v3_contract(schema)


@pytest.mark.parametrize("list_inputs", [False, True])
def test_float_constraints_compare_after_exact_float_projection(list_inputs: bool) -> None:
    from tools.compare_nodes import compare

    constraints = {"min": -(2**63 - 1), "max": 2**63 - 1, "step": 2**53 + 1, "round": False}
    reference = {
        "class_name": "PrimitiveFloat",
        "input_is_list": list_inputs,
        "input_types": {"required": {"value": ["FLOAT", constraints]}},
    }
    atom = {"kind": "concrete", "types": ["FLOAT"]}
    native = {
        "nodeType": "PrimitiveFloat",
        "interface": [
            {
                "role": "input",
                "id": "value",
                "type": {"kind": "list", "element": atom} if list_inputs else atom,
                "widget": {
                    "type": "NUMBER",
                    "min": -9.223372036854776e18,
                    "max": 9.223372036854776e18,
                    "step": 9007199254740992.0,
                    "round": False,
                },
            }
        ],
    }
    assert compare(reference, native) == []
    widget = native["interface"][0]["widget"]
    widget["min"] = -1e20
    assert any(".min" in difference for difference in compare(reference, native))
    widget["min"] = -9.223372036854776e18
    del widget["max"]
    assert any(".max" in difference for difference in compare(reference, native))
    widget["max"] = 9.223372036854776e18
    widget["round"] = 0.0
    assert any(".round" in difference for difference in compare(reference, native))
    widget["round"] = False
    constraints["round"] = 2**53 + 1
    widget["round"] = 9007199254740992.0
    assert compare(reference, native) == []
    reference["input_types"]["required"]["value"][0] = "INT"
    atom["types"] = ["INT"]
    constraints.clear()
    constraints["min"] = 2**63 - 2
    widget.clear()
    widget.update(type="NUMBER", min=str(2**63 - 1))
    assert any(".min" in difference for difference in compare(reference, native))


@pytest.mark.parametrize("direction,index", [("input", 0), ("output", 1)])
def test_wildcard_accepts_template_but_not_concrete_or_restricted_type(
    example_contract: tuple[dict, dict], direction: str, index: int
) -> None:
    from tools.compare_nodes import compare

    reference, native = example_contract
    if direction == "input":
        reference["input_types"]["required"]["value"] = ["*"]
    else:
        reference["return_types"][0] = "*"
    native["interface"][index]["type"] = {"kind": "variable", "templateId": "carry"}
    assert compare(reference, native) == []
    native["interface"][index]["type"]["allowed"] = ["INT"]
    assert compare(reference, native)
    native["interface"][index]["type"] = {"kind": "concrete", "types": ["INT"]}
    assert compare(reference, native)


@pytest.mark.parametrize(
    "input_list,output_list", [(False, False), (False, True), (True, False), (True, True)]
)
def test_list_execution_flags_do_not_change_declared_socket_types(
    example_contract: tuple[dict, dict], input_list: bool, output_list: bool
) -> None:
    from tools.compare_nodes import compare

    reference, native = example_contract
    reference["input_is_list"] = input_list
    reference["output_is_list"] = [output_list, False]
    assert compare(reference, native) == []
    index = 0 if input_list else 1
    native["interface"][index]["type"] = {
        "kind": "list",
        "element": {"kind": "concrete", "types": ["INT"]},
    }
    assert bool(compare(reference, native)) is not (input_list or output_list)
    native["interface"][index]["type"]["element"] = {
        "kind": "list",
        "element": {"kind": "concrete", "types": ["INT"]},
    }
    assert compare(reference, native)


def test_list_flags_do_not_hide_element_type_or_unflagged_output_drift(
    example_contract: tuple[dict, dict],
) -> None:
    from tools.compare_nodes import compare

    reference, native = example_contract
    reference["output_is_list"] = [True, False]
    native["interface"][1]["type"] = {
        "kind": "list",
        "element": {"kind": "concrete", "types": ["FLOAT"]},
    }
    assert compare(reference, native)
    native["interface"][1]["type"]["element"]["types"] = ["INT"]
    assert compare(reference, native) == []
    native["interface"][2]["type"] = {
        "kind": "list",
        "element": {"kind": "concrete", "types": ["FLOAT"]},
    }
    assert compare(reference, native)


def test_written_list_holds_exactly_the_intended_differences() -> None:
    from tools.compare_nodes import compare_registry

    def node(name: str, default: int) -> dict[str, Any]:
        field = {"role": "input", "id": "steps", "required": True, "default": default}
        field["type"] = {"kind": "concrete", "types": ["INT"]}
        return {"nodeType": name, "interface": [field]}

    reference = {
        "nodes": [
            {"class_name": name, "input_types": {"required": {"steps": ["INT", {"default": 1}]}}}
            for name in ("Listed", "Known", "Plain")
        ]
    }
    served = {"Listed": node("Listed", 2), "Known": node("Known", 3), "Plain": node("Plain", 1)}
    intended = {
        "differences": [
            {"class_name": "Listed", "difference": "inputs[0].default: 1 vs 2", "reason": "why"}
        ],
        "known": [{"class_name": "Known", "reason": "differed before"}],
    }

    def run() -> dict[str, Any]:
        return compare_registry(reference, {"nodes": served}, intended=intended)

    summary = run()
    assert summary["passed"], summary["difference_errors"]
    assert {row["class_name"]: row["status"] for row in summary["rows"]} == {
        "Listed": "differs as intended",
        "Known": "differs",
        "Plain": "identical",
    }
    for name, default, error in (
        ("Listed", 4, "differences are not exactly the listed ones: Listed"),
        ("Listed", 1, "listed as an intended difference but identical: Listed"),
        ("Known", 1, "listed as differing before the written list but identical: Known"),
        ("Plain", 5, "differs and is not on the written list: Plain"),
    ):
        before = served[name]
        served[name] = node(name, default)
        summary = run()
        assert not summary["passed"]
        assert summary["difference_errors"] == [error]
        served[name] = before
    intended["known"].append({"class_name": "Retired", "reason": "gone"})
    assert run()["difference_errors"] == [
        "listed difference names a class the reference lacks: Retired"
    ]


@pytest.mark.parametrize("named", (False, True))
@pytest.mark.parametrize("minimum", (0, 1))
@pytest.mark.parametrize("template_required", (False, True))
def test_autogrow_member_requiredness_matches_expanded_reference(
    named: bool, minimum: int, template_required: bool
) -> None:
    from tools.compare_nodes import compare_registry

    template: dict[str, Any] = {
        "input": {"required" if template_required else "optional": {"image": ["IMAGE"]}},
        "min": minimum,
    }
    family: dict[str, Any] = {
        "role": "inputFamily",
        "id": "images",
        "required": True,
        "minMembers": minimum,
        "optionalAfterMinimum": minimum > 0 and template_required,
        "template": [
            {
                "role": "input",
                "id": "image",
                "required": template_required and minimum > 0,
                "type": {"kind": "concrete", "types": ["IMAGE"]},
            }
        ],
    }
    if named:
        template["names"] = ["first", "fourth"]
        family["memberNames"] = ["first", "fourth"]
    else:
        template.update(prefix="image", max=4)
        family.update(memberPrefix="image", maxMembers=4)
    reference = {
        "nodes": [
            {
                "class_name": "Example",
                "input_types": {
                    "required": {"images": ["COMFY_AUTOGROW_V3", {"template": template}]}
                },
            }
        ]
    }
    registry = {"nodes": {"Example": {"nodeType": "Example", "interface": [family]}}}
    assert compare_registry(reference, registry)["passed"]
    if minimum > 0 and template_required:
        family["optionalAfterMinimum"] = False
        assert not compare_registry(reference, registry)["passed"]
        family["optionalAfterMinimum"] = True
    leaf = family["template"][0]
    if minimum == 0:
        leaf["required"] = True
        family["optionalAfterMinimum"] = True
        assert compare_registry(reference, registry)["passed"]
        family["optionalAfterMinimum"] = False
        leaf["required"] = False
    leaf["required"] = not leaf["required"]
    assert not compare_registry(reference, registry)["passed"]
    leaf["required"] = not leaf["required"]
    # Where ComfyUI lists the group is not compared (comfy-vibe-station#1101
    # comment 7093935921); its least member count and member marks are.
    family["required"] = False
    assert compare_registry(reference, registry)["passed"]
    family["required"] = True
    family["minMembers"] = minimum + 1
    assert not compare_registry(reference, registry)["passed"]
    family["minMembers"] = minimum
    leaf["type"] = {"kind": "concrete", "types": ["MASK"]}
    assert not compare_registry(reference, registry)["passed"]


@pytest.mark.parametrize("kind", ["autogrow", "group", "combo"])
@pytest.mark.parametrize("native_type", ["COMBO", "ASSET"])
def test_nested_inputs_preserve_file_slots_and_detect_child_drift(
    kind: str, native_type: str
) -> None:
    from tools.compare_nodes import compare_registry

    reference_children = {
        "required": {
            "file": ["COMBO", {"options": [], "file_input": True}],
            "strength": ["FLOAT", {"default": 0.75}],
        }
    }
    native_children = [
        {
            "role": "input",
            "id": "file",
            "required": True,
            "type": {"kind": "concrete", "types": [native_type]},
            "widget": {"type": "ASSET"},
        },
        {
            "role": "input",
            "id": "strength",
            "required": True,
            "type": {"kind": "concrete", "types": ["FLOAT"]},
            "default": 0.75,
        },
    ]
    if kind == "combo":
        reference_input = [
            "COMFY_DYNAMICCOMBO_V3",
            {
                "options": [
                    {"key": "selected", "inputs": reference_children},
                    {"key": "none", "inputs": {"required": {}}},
                ]
            },
        ]
        native_input = {
            "role": "dynamicCombo",
            "id": "settings",
            "required": True,
            "options": [
                {"key": "selected", "inputs": native_children},
                {"key": "none", "inputs": []},
            ],
        }
    else:
        native_input = {
            "role": "inputFamily",
            "id": "settings",
            "required": True,
            "template": native_children,
            "minMembers": 1,
            "maxMembers": 3,
        }
        if kind == "autogrow":
            # Autogrow has one scalar template; groups have a row of fields.
            reference_children["required"].pop("file")
            native_children.pop(0)
            reference_input = [
                "COMFY_AUTOGROW_V3",
                {
                    "template": {
                        "input": reference_children,
                        "min": 1,
                        "max": 3,
                        "prefix": "input",
                    }
                },
            ]
            native_input["memberPrefix"] = "input"
            native_input["optionalAfterMinimum"] = True
        else:
            reference_input = [
                "COMFY_DYNAMICGROUP_V3",
                {
                    "template": reference_children,
                    "min": 1,
                    "max": 3,
                },
            ]
    reference = {
        "nodes": [
            {
                "class_name": "Example",
                "input_types": {"required": {"settings": reference_input}},
                "return_types": [],
            }
        ]
    }
    registry = {"nodes": {"Example": {"nodeType": "Example", "interface": [native_input]}}}
    assert compare_registry(reference, registry)["passed"]

    if kind != "autogrow":
        native_children.reverse()
        assert not compare_registry(reference, registry)["passed"]
        native_children.reverse()
    native_children[-1]["default"] = 0.5
    result = compare_registry(reference, registry)
    assert not result["passed"]
    assert "0.75 vs 0.5" in result["rows"][0]["differences"]

    native_children[-1].update(
        type={"kind": "concrete", "types": ["COMBO"]},
        default="default",
        widget={"type": "COMBO", "options": ["default"]},
    )
    for declaration in (
        [{"value": "cpu", "condition": "anything"}],
        [{"pattern": ".*", "condition": "anything"}],
        ["bad"],
    ):
        reference_children["required"]["strength"] = [
            ["default", "cpu"],
            {"conditional_options": declaration},
        ]
        result = compare_registry(reference, registry)
        assert not result["passed"]
        assert "invalid conditional option declaration" in result["rows"][0]["differences"]


def test_moved_pack_census_uses_declared_rules_and_preserves_interface_drift() -> None:
    from tools.compare_nodes import SCOPE_RULES, compare_registry

    scope = json.loads(SCOPE_RULES.read_text())
    scope["migratedPacks"] = ["dinkster-text"]
    reference = {
        "nodes": [
            {"class_name": "StringConcatenate", "input_types": {}, "return_types": ["STRING"]},
            {"class_name": "UpscaleModelLoader", "input_types": {}, "return_types": []},
        ]
    }
    moved = {
        "nodeType": "dinkster.text.string_concatenate",
        "pack": "dinkster-text",
        "displayName": "StringConcatenate",
        "replacements": [
            {"from": "StringConcatenate", "cases": [{"to": "dinkster.text.string_concatenate"}]}
        ],
        "interface": [
            {"role": "output", "id": "result", "type": {"kind": "concrete", "types": ["STRING"]}}
        ],
    }
    served = {
        "dinkster.text.string_concatenate": moved,
        "UpscaleModelLoader": {"nodeType": "UpscaleModelLoader", "interface": []},
    }
    result = compare_registry(reference, {"nodes": served}, scope=scope)
    assert result["passed"]
    assert result["counts"] == {"identical": 2}
    assert result["pack_counts"] == {
        "dinkster-text": {"identical": 1},
        "dinkster-nodes-comfy": {"identical": 1},
    }
    assert result["rows"][0]["node_type"] == "dinkster.text.string_concatenate"
    assert not compare_registry(reference, {"nodes": served}, scope={**scope, "migratedPacks": []})[
        "passed"
    ]

    for owner in ("dinkster-upscale", None):
        moved["pack"] = owner
        result = compare_registry(reference, {"nodes": served}, scope=scope)
        assert not result["passed"]
        assert result["registry_errors"] == [
            f"core class id 'dinkster.text.string_concatenate' is claimed by pack {owner!r}"
        ]
    moved["pack"] = "dinkster-text"
    moved["interface"][0]["type"]["types"] = ["INT"]
    result = compare_registry(reference, {"nodes": served}, scope=scope)
    assert result["counts"] == {"differs": 1, "identical": 1}
    assert "STRING" in result["rows"][0]["differences"]
    moved["interface"][0]["type"]["types"] = ["STRING"]

    served["StringConcatenate"] = {**moved, "nodeType": "StringConcatenate"}
    result = compare_registry(reference, {"nodes": served}, scope=scope)
    assert not result["passed"]
    assert "retired class id remains registered: StringConcatenate" in result["registry_errors"]
    del served["dinkster.text.string_concatenate"]
    assert not compare_registry(reference, {"nodes": served}, scope=scope)["passed"]
    del served["StringConcatenate"]
    result = compare_registry(reference, {"nodes": served}, scope=scope)
    assert result["rows"][0]["status"] == "absent"


def test_census_support_nodes_require_declared_identity_owner_and_selected_pack() -> None:
    from dinkster_utilities.loop_lists import MakeList

    from tools.compare_nodes import SCOPE_RULES, compare_registry

    scope = json.loads(SCOPE_RULES.read_text())
    reference = {"nodes": [{"class_name": "Example", "input_types": {}, "return_types": []}]}
    node_type = MakeList.schema().node_type
    schema = {"nodeType": node_type, "pack": "dinkster-utilities", "interface": []}
    registry = {"nodes": {"Example": {"nodeType": "Example", "interface": []}, node_type: schema}}
    result = compare_registry(reference, registry)
    assert result["passed"]
    assert result["eligible_node_count"] == 1
    assert result["counts"] == {"identical": 1, "Dinkster-only": 1}
    for owner in ("custom-pack", None):
        schema["pack"] = owner
        assert compare_registry(reference, registry)["registry_errors"] == [
            f"core class id {node_type!r} is claimed by pack {owner!r}"
        ]
    schema["pack"] = "dinkster-utilities"
    scope["migratedPacks"].remove("dinkster-utilities")
    assert compare_registry(reference, registry, scope=scope)["registry_errors"] == [
        f"prefixed node id: {node_type}"
    ]


def test_census_rejects_ambiguous_sources_but_allows_two_sources_for_one_target() -> None:
    from tools.compare_nodes import compare_registry

    reference = {
        "nodes": [
            {"class_name": source, "input_types": {}, "return_types": []}
            for source in ("Original", "Alternate")
        ]
    }
    target = "dinkster.image.example"
    schema = {
        "nodeType": target,
        "pack": "dinkster-image",
        "displayName": "Example",
        "interface": [],
        "replacements": [
            {"from": source, "cases": [{"to": target}]} for source in ("Original", "Alternate")
        ],
    }
    for row in reference["nodes"]:
        row["display_name"] = "Example"
    registry = {"nodes": {target: schema}}
    assert compare_registry(reference, registry)["counts"] == {"identical": 2}
    other = "dinkster.image.other"
    registry["nodes"][other] = {
        **schema,
        "nodeType": other,
        "replacements": [{"from": "Original", "cases": [{"to": other}]}],
    }
    with pytest.raises(ValueError, match="duplicate replacement source class"):
        compare_registry(reference, registry)
    del registry["nodes"][other]
    schema["replacements"][0]["cases"][0]["to"] = other
    assert compare_registry(reference, registry)["registry_errors"] == [
        f"{target}: replacement requires registered targets and supported cases"
    ]
    registry["nodes"][other] = {**schema, "nodeType": other, "replacements": []}
    assert compare_registry(reference, registry)["registry_errors"] == [
        f"{target}: graph import requires recorded source bodies"
    ]
    rule = schema["replacements"][0]
    rule["sourceBody"] = []
    rule["cases"].append({"unsupported": "This mode needs manual repair."})
    result = compare_registry(reference, registry)
    assert not result["registry_errors"]
    assert result["counts"] == {"differs": 1, "identical": 1, "Dinkster-only": 1}
    assert result["rows"][0]["differences"] == "graph import only; not a registered native node"
    assert result["import_coverage"]["Original"] == {
        "kind": "graph",
        "declaring_node": target,
        "targets": [other],
        "supported_cases": 1,
        "unsupported_cases": ["This mode needs manual repair."],
        "warnings": [],
    }
    rule["cases"][0]["nodes"] = {"helper": {"type": "dinkster.image.missing"}}
    result = compare_registry(reference, registry)
    assert result["rows"][0]["status"] == "absent"
    assert result["registry_errors"] == [
        f"{target}: replacement requires registered targets and supported cases"
    ]


def test_same_target_graph_import_is_not_native_identical() -> None:
    from tools.compare_nodes import compare_registry

    target = "dinkster.utilities.example"
    helper = "dinkster.utilities.helper"
    case: dict[str, Any] = {"to": target}
    rule: dict[str, Any] = {"from": "Example", "cases": [case]}
    schema = {
        "nodeType": target,
        "pack": "dinkster-utilities",
        "displayName": "Example",
        "body": [],
        "replacements": [rule],
    }
    reference = {"nodes": [{"class_name": "Example", "input_types": {}, "return_types": []}]}
    registry = {"nodes": {target: schema}}
    assert compare_registry(reference, registry)["passed"]

    case["nodes"] = {"selection": {"type": helper}}
    case["links"] = [{"from": "selection:STRING", "to": "pick"}]
    registry["nodes"][helper] = {
        "nodeType": helper,
        "pack": "dinkster-utilities",
        "body": [],
    }
    result = compare_registry(reference, registry)
    assert result["registry_errors"] == [f"{target}: graph import requires recorded source bodies"]
    rule["sourceBody"] = []
    result = compare_registry(reference, registry)
    assert not result["passed"]
    assert not result["registry_errors"]
    assert result["counts"] == {"differs": 1, "Dinkster-only": 1}
    assert result["import_coverage"]["Example"]["targets"] == [target, helper]
    assert result["rows"][0]["differences"] == "graph import only; not a registered native node"


def test_training_import_rule_may_share_an_eligible_target_but_not_register_its_source() -> None:
    from tools.compare_nodes import compare_registry

    target = "dinkster.image.example"
    reference = {
        "nodes": [
            {"class_name": "Example", "input_types": {}, "return_types": []},
            {
                "class_name": "TrainingExample",
                "file": "comfy_extras/nodes_train.py",
                "input_types": {},
                "return_types": [],
            },
        ]
    }
    schema = {
        "nodeType": target,
        "pack": "dinkster-image",
        "displayName": "Example",
        "interface": [],
        "replacements": [
            {"from": source, "cases": [{"to": target}]} for source in ("Example", "TrainingExample")
        ],
    }
    registry = {"nodes": {target: schema}}
    result = compare_registry(reference, registry)
    assert result["passed"]
    assert result["counts"] == {"identical": 1, "excluded": 1}
    registry["nodes"]["TrainingExample"] = {"nodeType": "TrainingExample", "interface": []}
    assert (
        "excluded training-origin node remains registered: TrainingExample"
        in compare_registry(reference, registry)["registry_errors"]
    )
    del registry["nodes"]["TrainingExample"]
    schema["replacements"].pop(0)
    assert (
        "excluded training-origin node remains registered: TrainingExample"
        in compare_registry(reference, registry)["registry_errors"]
    )


@pytest.mark.parametrize(
    "selected,target,owner,wrong_owner",
    [
        (
            ["dinkster-3d", "dinkster-3d-models"],
            "dinkster.3d.models.example",
            "dinkster-3d-models",
            "dinkster-3d",
        ),
        (
            ["dinkster-3d-models", "dinkster-3d"],
            "dinkster.3d.models.example",
            "dinkster-3d-models",
            "dinkster-3d",
        ),
        (["dinkster-image"], "dinkster.pose.render", "dinkster-image", "dinkster-utilities"),
    ],
)
def test_census_nested_namespace_uses_specific_pack(
    selected: list[str], target: str, owner: str, wrong_owner: str
) -> None:
    from tools.compare_nodes import SCOPE_RULES, compare_registry

    scope = {**json.loads(SCOPE_RULES.read_text()), "migratedPacks": selected}
    schema = {
        "nodeType": target,
        "pack": owner,
        "displayName": "Example",
        "interface": [],
        "replacements": [{"from": "Example", "cases": [{"to": target}]}],
    }
    reference = {"nodes": [{"class_name": "Example", "input_types": {}, "return_types": []}]}
    registry = {"nodes": {target: schema}}
    assert compare_registry(reference, registry, scope=scope)["passed"]
    schema["pack"] = wrong_owner
    assert compare_registry(reference, registry, scope=scope)["registry_errors"] == [
        f"core class id {target!r} is claimed by pack {wrong_owner!r}"
    ]
    assert compare_registry(reference, registry, scope={**scope, "migratedPacks": []})[
        "registry_errors"
    ] == [f"prefixed node id: {target}"]


def test_namespace_rejects_core_id_ownership_and_nested_type_prefixes() -> None:
    from tools.compare_nodes import compare_registry

    reference = {"nodes": [{"class_name": "Example", "input_types": {}, "return_types": []}]}
    registry = {
        "nodes": {
            "Example": {"nodeType": "Example", "pack": "custom-pack", "interface": []},
            "Extra": {
                "nodeType": "Extra",
                "interface": [
                    {
                        "role": "output",
                        "id": "result",
                        "type": {
                            "kind": "list",
                            "element": {"kind": "concrete", "types": ["comfy.IMAGE"]},
                        },
                    }
                ],
            },
        }
    }
    result = compare_registry(reference, registry)
    assert not result["passed"]
    assert result["registry_errors"] == [
        "Extra: prefixed type name: comfy.IMAGE",
        "core class id 'Example' is claimed by pack 'custom-pack'",
    ]


@pytest.mark.parametrize("name", ["ImageCompare", "GLSLShader"])
def test_image_core_classes_keep_their_native_pack_ownership(name: str) -> None:
    from tools.compare_nodes import compare_registry

    reference = {"nodes": [{"class_name": name, "input_types": {}, "return_types": []}]}
    schema = {
        "nodeType": name,
        "displayName": name,
        "interface": [],
    }
    registry = _pack_registry(name, schema)
    node_type = schema["nodeType"]
    assert compare_registry(reference, registry)["passed"]
    schema["pack"] = "custom-pack"
    result = compare_registry(reference, registry)
    assert not result["passed"]
    assert result["registry_errors"] == [
        f"core class id {node_type!r} is claimed by pack 'custom-pack'"
    ]
    del schema["pack"]
    result = compare_registry(reference, registry)
    assert not result["passed"]
    assert result["registry_errors"] == [f"core class id {node_type!r} is claimed by pack None"]


@pytest.mark.parametrize("name", ["ComfySwitchNode", "StartLoop", "EndLoop"])
def test_engine_nodes_are_compared_despite_historical_exclusion_metadata(name: str) -> None:
    from tools.compare_nodes import compare_registry

    reference = {
        "nodes": [{"class_name": name, "input_types": {}, "return_types": ["INT"]}],
        "engine_exclusions": {name: ["loop semantics"]},
    }
    schema = {
        "nodeType": name,
        "interface": [
            {"role": "output", "id": "value", "type": {"kind": "concrete", "types": ["INT"]}}
        ],
    }
    registry = _pack_registry(name, schema)
    assert compare_registry(reference, registry)["counts"] == {"identical": 1}
    schema["interface"][0]["type"]["types"] = ["FLOAT"]
    result = compare_registry(reference, registry)
    assert not result["passed"]
    assert result["counts"] == {"differs": 1}
    assert result["engine_exclusions"] == {}
    assert compare_registry(reference, {"nodes": {}})["counts"] == {"absent": 1}


@pytest.mark.parametrize("v3", [False, True])
@pytest.mark.parametrize(
    "kind", ["model/vae", "model/diffusers", "directory/input", "directory/dataset"]
)
def test_source_marked_selections_require_exact_picker_kind_and_socket(kind: str, v3: bool) -> None:
    from dinkster_api.v1 import AssetWidget, Input, NodeSchema, TypeExpr, schema_to_wire

    from tools.compare_nodes import compare
    from tools.dump_comfy_nodes import FileChoices, annotate_files

    options = FileChoices(["source-option"], kind)
    spec = ("COMBO", {"options": options}) if v3 else (options,)
    row = {
        "class_name": "SelectionExample",
        "input_types": annotate_files({"required": {"selection": spec}}),
        "return_types": [],
    }
    schema = schema_to_wire(
        NodeSchema(
            node_type="SelectionExample",
            body=(
                Input(
                    "selection",
                    TypeExpr.union("COMBO", "ASSET")
                    if kind == "model/vae"
                    else TypeExpr.concrete("COMBO"),
                    widget=AssetWidget(kind=kind, selection=True),
                ),
            ),
        )
    )
    assert compare(row, schema) == []
    body = schema["body"]
    assert isinstance(body, list)
    item = body[0]
    assert isinstance(item, dict)
    widget = item["widget"]
    widget["kind"] = "directory/input" if kind != "directory/input" else "directory/dataset"
    assert compare(row, schema)
    widget["kind"] = kind
    widget.pop("selection")
    assert compare(row, schema)
    widget["selection"] = True
    original_type = item["type"]
    for invalid_type in (
        {"kind": "concrete", "types": ["ASSET"]},
        {"kind": "concrete", "types": ["STRING"]},
        {"kind": "union", "types": ["COMBO", "ASSET", "STRING"]},
        {"kind": "list", "element": original_type},
    ):
        item["type"] = invalid_type
        assert compare(row, schema)
    item["type"] = original_type
    unmarked = ["source-option"]
    row["input_types"] = annotate_files(
        {"required": {"selection": ("COMBO", {"options": unmarked}) if v3 else (unmarked,)}}
    )
    assert compare(row, schema)
