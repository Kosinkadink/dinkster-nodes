"""Core class names migrate to their first-party schemas without rewriting values."""

from __future__ import annotations

import importlib
import inspect
from dataclasses import replace
from pathlib import Path

import pytest
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_schema import schema_from_wire, schema_signature, schema_to_wire
from dinkster_workers import load_manifest
from dinkster_workers.host import load_pack


@pytest.mark.parametrize(
    ("module", "source", "target"),
    [
        (
            "dinkster_image.layers_from_bounding_boxes",
            "LayersFromBoundingBoxes",
            "dinkster.image.layers_from_bounding_boxes",
        ),
        (
            "dinkster_image.image_compositor",
            "ImageCompositor",
            "dinkster.image.image_compositor",
        ),
        ("dinkster_image.webcam", "WebcamCapture", "dinkster.image.webcam_capture"),
        (
            "dinkster_vision_moge.loader",
            "LoadMoGeModel",
            "dinkster.vision.moge.load_mo_ge_model",
        ),
        ("dinkster_3d.splat_mesh", "SplatToMesh", "dinkster.3d.splat_to_mesh"),
    ],
)
def test_core_class_pure_rename_preserves_graph_state(
    module: str, source: str, target: str
) -> None:
    node = getattr(importlib.import_module(module), source)
    manifest = load_manifest(Path(inspect.getfile(node)).parents[2] / "dinkster-pack.toml")
    worker, _, _, _ = load_pack(manifest)
    schema = worker.schemas[target]
    assert schema == node.define_schema()
    schema = schema_from_wire(schema_to_wire(schema))

    inputs: dict[str, object] = {
        spec.id: {"stored": index + 17} for index, spec in enumerate(schema.inputs)
    }
    if source == "LayersFromBoundingBoxes":
        inputs["bboxes"] = Link("boxes", "BOUNDING_BOX")
    inputs[schema.inputs[0].id] = Link("upstream", "output")
    old = GraphNode(source, inputs)
    consumer = GraphNode("unrelated.consumer", {"value": Link("ported", schema.outputs[-1].id)})
    graph = Graph({"ported": old, "consumer": consumer})
    schemas = {target: schema}
    migrated = migrate_node_replacements(graph, schemas)
    assert migrated.nodes["ported"] == replace(
        old, node_type=target, schema_signature=schema_signature(schema)
    )
    assert migrated.nodes["consumer"] == consumer
    assert graph.nodes["ported"] is old
    assert old.node_type == source
    assert migrate_node_replacements(migrated, schemas) == migrated


def test_wevisone_import_keeps_reference_boxes_and_detection_consumers() -> None:
    from dinkster_llm.wevisone import WeVisOneDetect

    schema = schema_from_wire(schema_to_wire(WeVisOneDetect.define_schema()))
    graph = Graph(
        {
            "detect": GraphNode(
                "WeVisOneDetect",
                {
                    "clip": Link("encoder", "clip"),
                    "image": Link("input", "image"),
                    "bboxes": Link("references", "regions"),
                    "task": "visual_prompt",
                    "query": "red kite",
                    "individual_masks": True,
                    "max_length": 317,
                },
            ),
            "boxes": GraphNode("consumer", {"value": Link("detect", "bboxes")}),
            "masks": GraphNode("consumer", {"value": Link("detect", "masks")}),
            "text": GraphNode("consumer", {"value": Link("detect", "text")}),
        }
    )
    migrated = migrate_node_replacements(graph, {schema.node_type: schema})
    detection = migrated.nodes["detect"]
    assert isinstance(detection, GraphNode)
    assert detection.node_type == schema.node_type
    assert detection.inputs == {
        "clip": Link("encoder", "clip"),
        "image": Link("input", "image"),
        "regions": Link("references", "regions"),
        "task": "visual_prompt",
        "query": "red kite",
        "individual_masks": True,
        "max_length": 317,
    }
    assert migrated.nodes["boxes"].inputs == {"value": Link("detect", "regions")}
    assert migrated.nodes["masks"] == graph.nodes["masks"]
    assert migrated.nodes["text"] == graph.nodes["text"]
