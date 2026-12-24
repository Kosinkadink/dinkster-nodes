"""RTX workflow replacement keeps selected settings and image connections."""

import pytest
from dinkster_api.v1 import Record
from dinkster_graph import Graph, GraphNode, Link, migrate_node_replacements
from dinkster_nvidia_rtx import NODES
from dinkster_nvidia_rtx.nodes import RTXVideoFrameGeneration


@pytest.mark.parametrize(
    ("source", "target", "inputs", "choices", "output"),
    [
        (
            "RTXVideoSuperResolution",
            "dinkster.nvidia.rtx.super_resolution",
            {
                "resize_type": "target dimensions",
                "resize_type.width": 728,
                "resize_type.height": 456,
                "quality": "DEBLUR_HIGH",
                "strength": 0.37,
                "image_encoding": "10-bit RGB (RGB10A2)",
            },
            {"resize_type": "target dimensions"},
            "upscaled_images",
        ),
        (
            "RTXVideoSuperResolution",
            "dinkster.nvidia.rtx.super_resolution",
            {
                "resize_type": "scale by multiplier",
                "resize_type.scale": 1.63,
                "quality": "ULTRA",
                "strength": 0.91,
                "image_encoding": "8-bit RGB",
            },
            {"resize_type": "scale by multiplier"},
            "upscaled_images",
        ),
        (
            "RTXTrueHDR",
            "dinkster.nvidia.rtx.hdr",
            {
                "contrast": 113,
                "saturation": 87,
                "middle_gray": 42,
                "luminance": 1400,
                "debanding": False,
                "output_colorspace": "HDR PQ",
            },
            {},
            "hdr_images",
        ),
        (
            "RTXVideoFrameGeneration",
            "dinkster.nvidia.rtx.frame_generation",
            {
                "generation_type": "specific timestep",
                "generation_type.timestep": 0.31,
                "mode": "HIGH",
                "automatic_shot_change_detection": False,
                "shot_change": True,
                "image_encoding": "10-bit RGB (RGB10A2)",
            },
            {"generation_type": "specific timestep"},
            "interpolated_images",
        ),
        (
            "RTXVideoFrameGeneration",
            "dinkster.nvidia.rtx.frame_generation",
            {
                "generation_type": "frame rate multiplier",
                "generation_type.multiplier": 5,
                "mode": "LOW",
                "automatic_shot_change_detection": True,
                "shot_change": False,
                "image_encoding": "8-bit RGB",
            },
            {"generation_type": "frame rate multiplier"},
            "interpolated_images",
        ),
    ],
)
def test_workflow_migration_preserves_settings_and_connections(
    source: str,
    target: str,
    inputs: dict[str, object],
    choices: dict[str, str],
    output: str,
) -> None:
    schemas = {node.schema().node_type: node.schema() for node in NODES}
    graph = Graph(
        {
            "effect": GraphNode(source, {"images": Link("source", "image"), **inputs}),
            "save": GraphNode("save", {"image": Link("effect", output)}),
        }
    )
    migrated = migrate_node_replacements(graph, schemas)
    effect = migrated.nodes["effect"]
    assert isinstance(effect, GraphNode)
    assert effect.node_type == target
    assert dict(effect.slot_variants) == choices
    assert dict(effect.inputs) == {
        "images": Link("source", "image"),
        **{key: value for key, value in inputs.items() if key not in choices},
    }
    assert migrated.nodes["save"].inputs["image"] == Link("effect", output)
    assert migrate_node_replacements(migrated, schemas) == migrated


def test_single_frame_keeps_rgb_and_drops_alpha_without_loading_effect() -> None:
    import numpy as np

    image = np.array([[[[0.13, 0.57, 0.91, 0.24], [0.83, 0.41, 0.07, 0.96]]]], dtype=np.float32)
    result = RTXVideoFrameGeneration.execute(
        images=image,
        generation_type=Record("frame rate multiplier", {"multiplier": 4}),
        mode="HIGH",
        automatic_shot_change_detection=False,
        shot_change=True,
    )
    np.testing.assert_array_equal(result["interpolated_images"], image[..., :3])
