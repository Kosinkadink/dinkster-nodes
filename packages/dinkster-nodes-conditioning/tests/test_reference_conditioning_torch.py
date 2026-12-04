"""Reference conditioning preserves independent graph branches."""

from __future__ import annotations

import torch
from dinkster_api.v1 import Item, Members, Record
from dinkster_conditioning.reference_conditioning import ReferenceLatent, ReferenceMultiLatent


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
    defaulted = ReferenceMultiLatent.execute(
        positive=positive, resolution=Record("keep resolution", {}), images=images
    )
    assert defaulted["positive"] is positive
    assert defaulted["negative"] is positive
    assert positive == [["positive", {"strength": 0.3}]]
    assert negative == [["negative", {"strength": 0.8}]]
    assert torch.equal(images[0].value, torch.full((1, 2, 3, 3), 0.7))
