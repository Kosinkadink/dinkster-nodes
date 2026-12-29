"""Workflow-local VAE noise from sampler provenance or private seed zero.

The inference factory leaves fixed model defaults alone. Its unseeded random
stream starts at zero for workflow replay without changing direct API defaults.
"""

from collections.abc import Mapping
from typing import Any


def decode_options(vae: Any, latent: Mapping[str, Any]) -> dict[str, Any]:
    factory = getattr(vae, "decode_options", None)
    if factory is None:
        return {}
    seed = latent.get("sampling_noise_seed")
    if type(seed) is not int or not 0 <= seed < 2**64:
        seed = None
    options = factory(seed=seed)
    if seed is None and (generator := options.get("generator")) is not None:
        # A missing model-specific default creates a private random generator.
        # Workflow replay starts that stream at zero; direct API calls stay random.
        generator.manual_seed(0)
    return options
