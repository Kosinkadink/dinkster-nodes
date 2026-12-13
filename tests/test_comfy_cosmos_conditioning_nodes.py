"""Cosmos image-conditioning schemas and representable video coverage."""

from __future__ import annotations

from typing import Any, cast

from dinkster_cosmos.cosmos_conditioning import (
    CosmosImageToVideoLatent,
    CosmosPredict2ImageToVideoLatent,
)


def test_cosmos_conditioning_reports_its_family_frame_coverage_without_a_vae() -> None:
    from dinkster_latent.image_dimensions import GetLatentSize

    for node, expected in (
        (CosmosImageToVideoLatent, (1, 1, 1, 9, 9)),
        (CosmosPredict2ImageToVideoLatent, (1, 5, 5, 9, 9)),
    ):
        for requested, represented in zip((1, 5, 6, 9, 10), expected, strict=True):
            latent = cast(
                dict[str, Any],
                node.execute(vae=None, width=96, height=64, length=requested, batch_size=1)[
                    "LATENT"
                ],
            )
            info = GetLatentSize.execute(latent=latent)
            assert info["picture_frames"] == represented
            assert info["pixel_width"] == 96 and info["pixel_height"] == 64
            assert latent["description"]["kind"] == "video"
