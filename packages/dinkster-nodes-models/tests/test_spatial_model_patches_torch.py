"""Token merging and tile choices follow the sampling call, not the global random stream."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from dinkster_models.spatial_model_patches import HyperTile, TomePatchModel


class Patcher:
    def clone(self) -> Patcher:
        return self

    def set_model_attn1_patch(self, patch: Any) -> None:
        self.attn1 = patch

    def set_model_attn1_output_patch(self, patch: Any) -> None:
        self.attn1_output = patch


def _options(seed: int | None = 5, block: int = 4, sigma: float = 1.5, side: int = 8) -> dict:
    options: dict[str, Any] = {
        "original_shape": (1, 4, side, side),
        "block": ("input", block),
        "block_index": 0,
        "sigmas": torch.tensor([sigma]),
    }
    if seed is not None:
        options["sample_seed"] = seed
    return options


def _merged(options: dict, global_seed: int = 0) -> torch.Tensor:
    patched = TomePatchModel.execute(model=Patcher(), ratio=0.5)["MODEL"]
    query = torch.randn(1, 64, 8, generator=torch.Generator().manual_seed(3))
    torch.manual_seed(global_seed)
    before = torch.get_rng_state()
    merged, _, _ = patched.attn1(query, None, None, options)
    assert torch.equal(torch.get_rng_state(), before)
    return merged


def _tiles(options: dict, global_seed: int = 0) -> int:
    patched = HyperTile.execute(
        model=Patcher(), tile_size=256, swap_size=3, max_depth=0, scale_depth=False
    )["MODEL"]
    torch.manual_seed(global_seed)
    before = torch.get_rng_state()
    query, _, _ = patched.attn1(torch.zeros(1, 128 * 128, 2), None, None, options)
    assert torch.equal(torch.get_rng_state(), before)
    return query.shape[0]


def _distinct(values: list[Any]) -> int:
    return len(
        {value if isinstance(value, int) else tuple(value.flatten().tolist()) for value in values}
    )


@pytest.mark.parametrize("draw,side", ((_merged, 8), (_tiles, 128)))
def test_draws_of_an_attention_call_follow_its_sampling_seed_step_and_block(
    draw: Any, side: int
) -> None:
    def options(**place: Any) -> dict:
        return _options(side=side, **place)

    # The same sampling call, step and block repeat, whatever the global stream holds.
    assert _distinct([draw(options(), global_seed) for global_seed in range(6)]) == 1
    # Other seeds, steps and blocks draw for themselves.
    assert _distinct([draw(options(seed=seed)) for seed in range(12)]) > 1
    assert _distinct([draw(options(sigma=float(step))) for step in range(12)]) > 1
    assert _distinct([draw(options(block=block)) for block in range(12)]) > 1
    # Outside sampling there is no seed, and the draw is that of seed 0.
    assert _distinct([draw(options(seed=None)), draw(options(seed=0))]) == 1
