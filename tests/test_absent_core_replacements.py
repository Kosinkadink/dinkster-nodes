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


def test_sampler_migration_preserves_links_and_maps_only_leftover_noise() -> None:
    from dinkster_sampling.standard_sampling import KSamplerAdvanced, PrepareSampling

    port = "return_with_leftover_noise"
    link = Link("choice", "value")
    for cls in (PrepareSampling, KSamplerAdvanced):
        schema = schema_from_wire(schema_to_wire(cls.define_schema()))
        schemas = {schema.node_type: schema}
        sources = [schema.node_type]
        if cls is KSamplerAdvanced:
            sources.append("KSamplerAdvanced")
        for source in sources:
            for raw, expected in (("disable", False), ("enable", True), (link, link)):
                node = GraphNode(source, {port: raw, "add_noise": "disable"})
                migrated = migrate_node_replacements(Graph({"n": node}), schemas)
                result = migrated.nodes["n"]
                assert isinstance(result, GraphNode) and result.node_type == schema.node_type
                assert result.inputs[port] == expected
                assert result.inputs["add_noise"] == "disable"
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


def test_vhs_split_preserves_positions_and_connected_counts() -> None:
    import torch
    from dinkster_api.v1 import materialize_image, materialize_latent
    from dinkster_image.media_batch import SplitBatch
    from dinkster_image.size import ImageInfo
    from dinkster_latent.image_dimensions import GetLatentSize
    from dinkster_latent.latent import SplitLatentBatch

    implementations = {
        node.schema().node_type: node
        for node in (SplitBatch, SplitLatentBatch, ImageInfo, GetLatentSize)
    }
    schemas = {key: node.schema() for key, node in implementations.items()}
    for source, input_id, node, shape in (
        ("VHS_SplitImages", "images", SplitBatch, (3, 1, 1, 1)),
        ("VHS_SplitMasks", "mask", SplitBatch, (3, 1, 1)),
        ("VHS_SplitLatents", "latents", SplitLatentBatch, (3, 1, 1, 1)),
    ):
        values = torch.tensor([2.0, 7.0, 13.0]).reshape(shape)
        batch = {"samples": values} if node is SplitLatentBatch else values
        for position, cut in ((None, 0), (0, 0), (-1, 2), (2, 2)):
            for counts in ((), ("A_count",), ("B_count",), ("A_count", "B_count")):
                inputs: dict[str, object] = {input_id: batch}
                if position is not None:
                    inputs["split_index"] = position
                graph = Graph(
                    {
                        "split": GraphNode(source, inputs),
                        **{
                            count: GraphNode("consumer", {"value": Link("split", count)})
                            for count in counts
                        },
                    }
                )
                migrated = migrate_node_replacements(graph, schemas)
                split = migrated.nodes["split"]
                split_at = split.inputs["split_at"]
                assert isinstance(split_at, int)
                result = node.execute(batch=split.inputs["batch"], split_at=split_at)
                for output, expected in (("first", values[:cut]), ("second", values[cut:])):
                    actual = (
                        materialize_latent(result[output])["samples"]
                        if node is SplitLatentBatch
                        else materialize_image(result[output])
                    )
                    assert torch.equal(actual, expected)
                helpers = {
                    key: value
                    for key, value in migrated.nodes.items()
                    if isinstance(value, GraphNode)
                    and value.node_type
                    in (ImageInfo.schema().node_type, GetLatentSize.schema().node_type)
                }
                assert len(helpers) == len(counts)
                for count in counts:
                    link = migrated.nodes[count].inputs["value"]
                    assert isinstance(link, Link)
                    helper = helpers[link.node_id]
                    helper_input = helper.inputs["latent" if node is SplitLatentBatch else "image"]
                    assert isinstance(helper_input, Link)
                    info = (
                        GetLatentSize.execute(latent=result[helper_input.output_id])
                        if node is SplitLatentBatch
                        else ImageInfo.execute(image=result[helper_input.output_id])
                    )
                    assert info[link.output_id] == (cut if count == "A_count" else 3 - cut)
        wire = Link("position", "value")
        migrated = migrate_node_replacements(
            Graph({"split": GraphNode(source, {input_id: batch, "split_index": wire})}),
            schemas,
        ).nodes["split"]
        assert migrated.inputs["split_at"] == wire
