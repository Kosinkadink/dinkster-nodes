"""Reference conditioning preserves independent graph branches."""

from __future__ import annotations

import importlib

import pytest
import torch
from dinkster_api.v1 import Item, Members, Record, initialize_inference_process
from dinkster_core.conditioning.reference_conditioning import ReferenceLatent, ReferenceMultiLatent


def test_reference_latent_appends_without_mutating_shared_conditioning() -> None:
    existing = torch.tensor([2.0, 5.0], dtype=torch.float64)
    added = torch.tensor([7.0, 11.0], dtype=torch.float64)
    references = [existing]
    source = [
        ["first", {"reference_latents": references, "strength": 0.3}],
        ["second", {"reference_latents": None, "strength": 0.8}],
    ]
    for _ in range(2):
        result = ReferenceLatent.execute(conditioning=source, latent={"samples": added})[
            "CONDITIONING"
        ]
        assert result[0][0] == "first" and result[1][0] == "second"
        assert result[0][1]["strength"] == 0.3
        assert result[1][1]["strength"] == 0.8
        assert len(result[0][1]["reference_latents"]) == 2
        assert torch.equal(result[0][1]["reference_latents"][0], torch.tensor([2.0, 5.0]))
        assert torch.equal(result[0][1]["reference_latents"][1], torch.tensor([7.0, 11.0]))
        assert len(result[1][1]["reference_latents"]) == 1
        assert torch.equal(result[1][1]["reference_latents"][0], torch.tensor([7.0, 11.0]))
    assert len(references) == 1
    assert torch.equal(references[0], torch.tensor([2.0, 5.0]))
    assert source[0][1]["reference_latents"] is references
    assert source[1][1]["reference_latents"] is None


def test_reference_multi_latent_without_vae_ignores_images_and_defaults_negative() -> None:
    positive = [["positive", {"strength": 0.3}]]
    negative = [["negative", {"strength": 0.8}]]
    images = Members((Item("second", torch.full((1, 2, 3, 3), 0.7)),))
    supplied = ReferenceMultiLatent.execute(
        positive=positive,
        negative=negative,
        resolution=Record("keep resolution", {}),
        images=images,
    )
    assert supplied["positive"] is positive
    assert supplied["negative"] is negative
    latent = supplied["empty_latent"]
    assert latent["samples"].shape == (1, 4, 128, 128)
    assert torch.count_nonzero(latent["samples"]) == 0
    assert latent["description"] == {"kind": "picture"}
    assert latent["downscale_ratio_spacial"] == 8
    defaulted = ReferenceMultiLatent.execute(
        positive=positive, resolution=Record("keep resolution", {}), images=images
    )
    assert defaulted["positive"] is positive
    assert defaulted["negative"] is positive
    assert positive == [["positive", {"strength": 0.3}]]
    assert negative == [["negative", {"strength": 0.8}]]
    assert torch.equal(images[0].value, torch.full((1, 2, 3, 3), 0.7))


@pytest.mark.parametrize("resize", (False, True), ids=("original-size", "resized"))
def test_encoded_references_follow_member_order_without_mutating_sources(resize: bool) -> None:
    initialize_inference_process()
    vae = importlib.import_module("dinkster_inference.sd").VAE(
        sd={"pixel_space_vae": torch.tensor(1.0)},
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    first_rgb = torch.tensor([0.125, 0.375, 0.875])
    second_rgb = torch.tensor([0.75, 0.25, 0.5])
    first = first_rgb.expand(1, 2, 3, 3).clone()
    second = second_rgb.expand(1, 4, 2, 3).clone()
    images = Members((Item("image9", first), Item("image5", None), Item("image1", second)))
    old_positive = torch.tensor([2.0, 5.0])
    old_negative = torch.tensor([7.0, 11.0])
    positive = [["positive", {"reference_latents": [old_positive], "strength": 0.3}]]
    negative = [["negative", {"reference_latents": [old_negative], "strength": 0.8}]]
    resolution = (
        Record("resize", {"megapixels": 24 / 1024**2}) if resize else Record("keep resolution", {})
    )
    # The supported pixel-space VAE encodes RGB as 2 * pixels - 1 in BCHW.
    # Lanczos uses 8-bit images, truncating these constant colors before resize.
    first_size, second_size = ((4, 6), (7, 3)) if resize else ((2, 3), (4, 2))
    encoded_first_rgb = torch.tensor([31, 95, 223]) / 255 if resize else first_rgb
    encoded_second_rgb = torch.tensor([191, 63, 127]) / 255 if resize else second_rgb
    expected_first = (2 * encoded_first_rgb - 1).reshape(1, 3, 1, 1).expand(1, 3, *first_size)
    expected_second = (2 * encoded_second_rgb - 1).reshape(1, 3, 1, 1).expand(1, 3, *second_size)
    for _ in range(2):
        result = ReferenceMultiLatent.execute(
            positive=positive, negative=negative, resolution=resolution, vae=vae, images=images
        )
        for key, old, text, strength in (
            ("positive", old_positive, "positive", 0.3),
            ("negative", old_negative, "negative", 0.8),
        ):
            output = result[key]
            assert output[0][0] == text
            assert output[0][1]["strength"] == strength
            references = output[0][1]["reference_latents"]
            assert len(references) == 3
            torch.testing.assert_close(references[0], old, rtol=0, atol=0)
            torch.testing.assert_close(references[1], expected_first, rtol=0, atol=1e-6)
            torch.testing.assert_close(references[2], expected_second, rtol=0, atol=1e-6)
        torch.testing.assert_close(
            result["empty_latent"]["samples"], torch.zeros_like(expected_first), rtol=0, atol=0
        )
    assert len(positive[0][1]["reference_latents"]) == 1
    assert len(negative[0][1]["reference_latents"]) == 1
    torch.testing.assert_close(positive[0][1]["reference_latents"][0], old_positive, rtol=0, atol=0)
    torch.testing.assert_close(negative[0][1]["reference_latents"][0], old_negative, rtol=0, atol=0)
    torch.testing.assert_close(first, first_rgb.expand(1, 2, 3, 3), rtol=0, atol=0)
    torch.testing.assert_close(second, second_rgb.expand(1, 4, 2, 3), rtol=0, atol=0)
