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
            "dinkster_media.image.image_compositor",
            "ImageCompositor",
            "dinkster.image.image_compositor",
        ),
        ("dinkster_media.image.webcam", "WebcamCapture", "dinkster.image.webcam_capture"),
        (
            "dinkster_vision.moge.loader",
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
    root = importlib.import_module(module.partition(".")[0])
    manifest = load_manifest(Path(inspect.getfile(root)).parents[2] / "dinkster-pack.toml")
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
    from dinkster_core.sampling.standard_sampling import KSamplerAdvanced, PrepareSampling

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
    from dinkster_model_families.llm.wevisone import WeVisOneDetect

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
    from dinkster_core.latent.image_dimensions import GetLatentSize
    from dinkster_core.latent.latent import SplitLatentBatch
    from dinkster_media.image.media_batch import SplitBatch
    from dinkster_media.image.size import ImageInfo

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


@pytest.mark.parametrize("source", ["TextGenerate", "dinkster.llm.text_generate", "TextGenerateV2"])
@pytest.mark.parametrize("mode", ["on", "off"])
def test_text_generate_moves_scalar_media_without_changing_sampling_or_consumers(
    source: str, mode: str
) -> None:
    from dinkster_model_families.llm.text_generation import TextGenerateV2
    from dinkster_schema.replace import validate_replacement_references

    schema = schema_from_wire(schema_to_wire(TextGenerateV2.define_schema()))
    assert validate_replacement_references({schema.node_type: schema}) == ()
    inputs: dict[str, object] = {
        "clip": Link("encoder", "clip"),
        "prompt": "<start_of_turn>user\n<image_soft_token>Inspect<end_of_turn>",
        "image": Link("pictures", "image"),
        "video": {"assetId": "video-17"},
        "audio": {"assetId": "audio-31"},
        "max_length": 97,
        "thinking": True,
        "use_default_template": False,
        "mtp": "off",
        "system_prompt": "stored system",
        "model_state": Link("conversation", "model_state"),
    }
    media_paths = (
        {"image": "images.image7", "video": "videos.video3", "audio": "audios.audio5"}
        if source == "TextGenerateV2"
        else {"image": "image", "video": "video", "audio": "audio"}
    )
    for old, new in media_paths.items():
        inputs[new] = inputs.pop(old)
    sampling = {
        "sampling_mode.seed": 2**64 - 19,
        "sampling_mode.temperature": 0.43,
        "sampling_mode.top_k": Link("settings", "top_k"),
        "sampling_mode.top_p": 0.82,
        "sampling_mode.min_p": 0.12,
        "sampling_mode.repetition_penalty": 1.13,
        "sampling_mode.presence_penalty": 0.37,
    }
    inputs.update(sampling)
    consumers = {
        output: GraphNode("consumer", {"value": Link("generate", output)})
        for output in ("generated_text", "thinking", "model_state")
    }
    graph = Graph(
        {
            "generate": GraphNode(source, inputs, slot_variants={"sampling_mode": mode}),
            **consumers,
        }
    )
    migrated = migrate_node_replacements(graph, {schema.node_type: schema})
    generate = migrated.nodes["generate"]
    assert isinstance(generate, GraphNode)
    assert generate.node_type == schema.node_type
    assert generate.slot_variants == {"sampling_mode": mode}
    expected = {key: value for key, value in inputs.items() if key not in media_paths.values()}
    if mode == "off":
        expected = {key: value for key, value in expected.items() if key not in sampling}
    expected.update(
        {
            "images.image7" if source == "TextGenerateV2" else "images.image1": inputs[
                media_paths["image"]
            ],
            "videos.video3" if source == "TextGenerateV2" else "videos.video1": inputs[
                media_paths["video"]
            ],
            "audios.audio5" if source == "TextGenerateV2" else "audios.audio1": inputs[
                media_paths["audio"]
            ],
        }
    )
    assert generate.inputs == expected
    for output, consumer in consumers.items():
        assert migrated.nodes[output] == consumer
    assert migrate_node_replacements(migrated, {schema.node_type: schema}) == migrated
