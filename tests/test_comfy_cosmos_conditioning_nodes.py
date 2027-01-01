"""Cosmos image-conditioning schemas and representable video coverage."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, cast

from dinkster_api.v1 import CORE_INT, IMAGE_TYPE, LATENT_TYPE, VAE_TYPE, NumberWidget, TypeExpr
from dinkster_model_families.cosmos import NODES
from dinkster_model_families.cosmos.cosmos_conditioning import (
    CosmosImageToVideoLatent,
    CosmosPredict2ImageToVideoLatent,
)
from dinkster_schema import claim_covers


def test_cosmos_conditioning_schemas_match_the_public_contract() -> None:
    manifest = tomllib.loads(
        (
            Path(__file__).resolve().parents[1]
            / "packages/dinkster-nodes-model-families/dinkster-pack.toml"
        ).read_text(encoding="ascii")
    )
    integer = TypeExpr.concrete(CORE_INT)
    image = TypeExpr.concrete(IMAGE_TYPE)
    latent = TypeExpr.concrete(LATENT_TYPE)
    vae = TypeExpr.concrete(VAE_TYPE)
    for node, node_type, defaults, length_step in (
        (
            CosmosImageToVideoLatent,
            "dinkster.cosmos.cosmos_image_to_video_latent",
            (1280, 704, 121),
            8,
        ),
        (
            CosmosPredict2ImageToVideoLatent,
            "dinkster.cosmos.cosmos_predict2_image_to_video_latent",
            (848, 480, 93),
            4,
        ),
    ):
        assert node in NODES
        schema = node.define_schema()
        assert schema.node_type == node_type
        assert any(
            claim_covers(namespace, node_type) for namespace in manifest["pack"]["namespaces"]
        )
        assert schema.category == "model/conditioning/cosmos"
        assert [(input.id, input.type) for input in schema.inputs] == [
            ("vae", vae),
            ("width", integer),
            ("height", integer),
            ("length", integer),
            ("batch_size", integer),
            ("start_image", image),
            ("end_image", image),
        ]
        assert [input.required for input in schema.inputs] == [
            True,
            True,
            True,
            True,
            True,
            False,
            False,
        ]
        assert [input.default for input in schema.inputs] == [None, *defaults, 1, None, None]
        for input, minimum, maximum, step in zip(
            schema.inputs[1:5],
            (16, 16, 1, 1),
            (16384, 16384, 16384, 4096),
            (16, 16, length_step, None),
            strict=True,
        ):
            assert isinstance(input.widget, NumberWidget)
            assert (input.widget.min, input.widget.max, input.widget.step) == (
                minimum,
                maximum,
                step,
            )
        assert [(output.id, output.type, output.optional) for output in schema.outputs] == [
            ("LATENT", latent, False)
        ]


def test_cosmos_conditioning_reports_its_family_frame_coverage_without_a_vae() -> None:
    from dinkster_core.latent.image_dimensions import GetLatentSize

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
