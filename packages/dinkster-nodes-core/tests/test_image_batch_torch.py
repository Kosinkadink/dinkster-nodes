"""Public CPU image dimension and rebatch behavior."""

from __future__ import annotations

from typing import Any

import torch
from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_INT,
    IMAGE_TYPE,
    LATENT_TYPE,
    Input,
    Node,
    NodeSchema,
    Output,
    TypeExpr,
)
from dinkster_core.latent.rebatch import RebatchImages, RebatchLatents


def test_rebatch_preserves_frame_order_and_latent_indices() -> None:
    first = torch.arange(2 * 3 * 5 * 3, dtype=torch.float32).reshape(2, 3, 5, 3)
    second = torch.full((1, 3, 5, 3), 123.0)
    images = RebatchImages.execute(images=[first, second], batch_size=2)["IMAGE"]
    assert len(images) == 2
    assert torch.equal(images[0], first)
    assert torch.equal(images[1], second)

    grey = torch.full((2, 3, 5, 1), 0.2)
    rgba = torch.tensor([0.3, 0.5, 0.7, 0.4]).expand(1, 3, 5, 4)
    images = RebatchImages.execute(images=[grey[:1], rgba, grey[1:]], batch_size=2)["IMAGE"]
    torch.testing.assert_close(images[0][0], torch.tensor([0.2, 0.2, 0.2, 1.0]).expand(3, 5, 4))
    torch.testing.assert_close(images[0][1:], rgba)
    torch.testing.assert_close(images[1], grey[1:])

    samples = torch.arange(3 * 4 * 2 * 5, dtype=torch.float32).reshape(3, 4, 2, 5)
    latents = RebatchLatents.execute(
        latents=[{"samples": samples, "batch_index": [8, 3, 11]}], batch_size=2
    )["LATENT"]
    assert [item["batch_index"] for item in latents] == [[8, 3], [11]]
    assert torch.equal(latents[0]["samples"], samples[:2])
    assert torch.equal(latents[1]["samples"], samples[2:])
    assert all("noise_mask" not in item for item in latents)

    mask = torch.full((1, 1, 2, 3), 0.25)
    masked = RebatchLatents.execute(
        latents=[{"samples": torch.zeros((2, 4, 2, 3)), "noise_mask": mask}], batch_size=2
    )["LATENT"]
    assert torch.equal(masked[0]["noise_mask"], mask.repeat(2, 1, 1, 1))
    assert mask.shape == (1, 1, 2, 3)

    unequal_masks = torch.tensor([0.25, 0.75]).reshape(2, 1, 1, 1).expand(2, 1, 2, 5)
    masked = RebatchLatents.execute(
        latents=[{"samples": samples, "noise_mask": unequal_masks, "batch_index": [8, 3, 11]}],
        batch_size=2,
    )["LATENT"]
    torch.testing.assert_close(masked[0]["noise_mask"], unequal_masks)
    torch.testing.assert_close(masked[1]["noise_mask"], unequal_masks[1:])
    assert [item["batch_index"] for item in masked] == [[8, 3], [11]]


class DimensionSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "image-dimension-fixture.source",
            body=(
                Input("video", TypeExpr.concrete(CORE_BOOLEAN)),
                Output("image", TypeExpr.concrete(IMAGE_TYPE)),
                Output("latent", TypeExpr.concrete(LATENT_TYPE)),
            ),
        )

    @classmethod
    def execute(cls, *, video: bool) -> Any:
        return cls.outputs(
            image=torch.zeros((2, 3, 7, 4)),
            latent={"samples": torch.zeros((3, 4, 5, 6, 9) if video else (3, 4, 6, 9))},
        )


class RebatchSource(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return NodeSchema(
            "rebatch-fixture.source",
            body=(
                Output("images", TypeExpr.list_of(TypeExpr.concrete(IMAGE_TYPE))),
                Output("latents", TypeExpr.list_of(TypeExpr.concrete(LATENT_TYPE))),
                Output("sizes", TypeExpr.list_of(TypeExpr.concrete(CORE_INT))),
            ),
        )

    @classmethod
    def execute(cls) -> Any:
        return cls.outputs(
            images=[torch.zeros((1, 3, 7, 3)), torch.ones((2, 3, 7, 3))],
            latents=[
                {
                    "samples": torch.zeros((1, 4, 2, 5)),
                    "batch_index": [8],
                },
                {
                    "samples": torch.ones((2, 4, 2, 5)),
                    "batch_index": [3, 11],
                },
            ],
            sizes=[2, 1],
        )
