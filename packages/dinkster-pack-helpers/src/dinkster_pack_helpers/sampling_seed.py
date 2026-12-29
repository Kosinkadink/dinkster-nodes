"""The sampling seed mark of a latent made from several latents."""

from collections.abc import Iterable, Mapping
from typing import Any


def merge_sampling_noise_seed(result: dict[str, Any], sources: Iterable[Mapping[str, Any]]) -> None:
    """Mark `result` with the sampling seed its sources share, and unmark it otherwise.

    A sampled latent carries the noise seed of its sampling, and a decoder that draws noise
    repeats with it. A latent made from samplings of different seeds, or from a sampled and
    an unsampled latent, has no one sampling to repeat with.
    """
    seeds = [source.get("sampling_noise_seed") for source in sources]
    if seeds and all(type(seed) is int and seed == seeds[0] for seed in seeds):
        result["sampling_noise_seed"] = seeds[0]
    else:
        result.pop("sampling_noise_seed", None)
