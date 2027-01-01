"""CPU tensor and hosted execution behavior for ComfyUI compositing nodes."""

from __future__ import annotations

import numpy as np
import torch
from dinkster_api.v1 import (
    CORE_FLOAT,
    IMAGE_TYPE,
    MASK_TYPE,
    Record,
    TypeExpr,
)
from dinkster_graph import Graph, GraphNode, migrate_node_replacements
from dinkster_media.image.ported.compositing import (
    JoinImageWithAlpha,
    PorterDuffImageComposite,
    SplitImageChannels,
    SplitImageWithAlpha,
)

_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)


def test_compositing_materializes_decoded_masks() -> None:
    source = torch.full((1, 2, 3, 3), 0.8)
    destination = torch.full((1, 2, 3, 3), 0.2)
    source_alpha = np.full((1, 2, 3), 0.75, dtype=np.float32)
    destination_alpha = np.full((1, 2, 3), 0.25, dtype=np.float32)
    result = PorterDuffImageComposite.execute(
        source=source,
        source_alpha=source_alpha,
        destination=destination,
        destination_alpha=destination_alpha,
        mode="SRC_OVER",
    )
    torch.testing.assert_close(result["IMAGE"], torch.full((1, 2, 3, 3), 5.0 / 13.0))
    torch.testing.assert_close(result["MASK"], torch.full((1, 2, 3), 3.0 / 16.0))

    schema = PorterDuffImageComposite.schema()
    imported = migrate_node_replacements(
        Graph({"composite": GraphNode("PorterDuffImageComposite", {"mode": "SRC_OVER"})}),
        {schema.node_type: schema},
    ).nodes["composite"]
    assert isinstance(imported, GraphNode)
    assert imported.slot_variants == {"if_sizes_differ": "resize to the destination"}
    assert imported.inputs == {
        "mode": "SRC_OVER",
        "if_sizes_differ.method": "bicubic",
        "if_sizes_differ.antialias": False,
        "if_sizes_differ.fit": "fill and crop",
        "if_counts_differ": "stop at the shorter",
    }
    batches = {
        "source": source.repeat(2, 1, 1, 1),
        "source_alpha": source_alpha,
        "destination": destination.repeat(3, 1, 1, 1),
        "destination_alpha": np.repeat(destination_alpha, 2, axis=0),
    }
    matched = PorterDuffImageComposite.execute(
        **batches,
        mode=imported.inputs["mode"],
        if_counts_differ=imported.inputs["if_counts_differ"],
        if_sizes_differ=Record(
            imported.slot_variants["if_sizes_differ"],
            {
                key.removeprefix("if_sizes_differ."): value
                for key, value in imported.inputs.items()
                if key.startswith("if_sizes_differ.")
            },
        ),
    )
    torch.testing.assert_close(matched["IMAGE"], result["IMAGE"])
    torch.testing.assert_close(matched["MASK"], result["MASK"])
    native = PorterDuffImageComposite.execute(**batches, mode="SRC_OVER")
    assert len(native["IMAGE"]) == 3

    split = SplitImageWithAlpha.execute(
        image=torch.cat((source, torch.full((1, 2, 3, 1), 0.25)), -1)
    )
    joined = JoinImageWithAlpha.execute(image=split["IMAGE"], alpha=source_alpha)["IMAGE"]
    torch.testing.assert_close(joined[..., 3], torch.full((1, 2, 3), 0.25))


def test_join_matches_masks_and_pairs_by_selected_count_policy() -> None:
    image = torch.tensor([0.2, 0.7]).reshape(2, 1, 1, 1).expand(2, 3, 5, 1)
    masks = torch.arange(24).reshape(3, 2, 4).float() / 24
    opacity = (
        1
        - torch.nn.functional.interpolate(
            masks[:, None], size=(3, 5), mode="bilinear", align_corners=False
        )[:, 0]
    )
    policy = Record(
        "resize to the first", {"method": "bilinear", "antialias": False, "fit": "stretch"}
    )
    for counts, indexes in (
        ("repeat the last", [0, 1, 1]),
        ("cycle", [0, 1, 0]),
        ("stop at the shorter", [0, 1]),
    ):
        result = JoinImageWithAlpha.execute(
            image=image,
            alpha=masks,
            if_sizes_differ=policy,
            if_counts_differ=counts,
        )["IMAGE"]
        expected = torch.cat(
            (image[indexes].expand(-1, -1, -1, 3), opacity[: len(indexes), :, :, None]), -1
        )
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_channel_split_outputs_grayscale_rgb_images_and_inverted_alpha() -> None:
    image = np.array([[[[0.2, 0.7, 0.4, 0.3], [0.8, 0.1, 0.9, 1.0]]]], dtype=np.float32)
    split = SplitImageChannels.execute(image=image)
    for key, values in (
        ("red", [0.2, 0.8]),
        ("green", [0.7, 0.1]),
        ("blue", [0.4, 0.9]),
    ):
        expected = torch.tensor([[[[v, v, v] for v in values]]])
        torch.testing.assert_close(split[key], expected)
    torch.testing.assert_close(split["alpha"], torch.tensor([[[0.7, 0.0]]]))

    rgb = SplitImageChannels.execute(image=image[..., :3])
    torch.testing.assert_close(rgb["alpha"], torch.zeros((1, 1, 2)))
    grayscale = SplitImageChannels.execute(image=torch.tensor([[[[0.6], [0.3]]]]))
    expected_gray = torch.tensor([[[[0.6, 0.6, 0.6], [0.3, 0.3, 0.3]]]])
    for key in ("red", "green", "blue"):
        torch.testing.assert_close(grayscale[key], expected_gray)
    torch.testing.assert_close(grayscale["alpha"], torch.zeros((1, 1, 2)))
