"""Allocate an empty four-channel picture latent on the intermediate device."""

import importlib

from dinkster_api.v1 import initialize_inference_process


def empty_picture_latent(*, width: int, height: int, batch_size: int = 1) -> dict[str, object]:
    initialize_inference_process()
    torch = importlib.import_module("torch")
    management = importlib.import_module("dinkster_inference.model_management")
    samples = torch.zeros(
        [batch_size, 4, height // 8, width // 8],
        device=management.intermediate_device(),
        dtype=management.intermediate_dtype(),
    )
    return {
        "samples": samples,
        "downscale_ratio_spacial": 8,
        "description": {"kind": "picture"},
    }
