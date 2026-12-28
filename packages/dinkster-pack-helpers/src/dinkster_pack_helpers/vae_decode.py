"""Execution-local VAE noise from optional sampler provenance."""

from collections.abc import Mapping
from typing import Any


def decode_options(vae: Any, latent: Mapping[str, Any]) -> dict[str, Any]:
    factory = getattr(vae, "decode_options", None)
    if factory is None:
        return {}
    seed = latent.get("sampling_noise_seed")
    if type(seed) is not int or not 0 <= seed < 2**64:
        seed = None
    return factory(seed=seed)
