"""Encode independent pictures in fixed parts and preserve whole temporal inputs."""

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    IndependentImageOperation,
    image_input,
    materialize_image,
    report_log,
)

IMAGE_ENCODING = IndependentImageOperation(part_size=1)


def encode_images(
    vae: Any,
    pixels: object,
    *,
    tiles: bool = False,
    tile_size: int = 512,
    overlap: int = 64,
    temporal_size: int = 64,
    temporal_overlap: int = 8,
) -> Any:
    part = 0
    recovered_parts: list[dict[str, object]] = []

    def encode(image: Any) -> Any:
        nonlocal part
        part += 1
        image = materialize_image(image_input(image))

        def tiled_fallback(settings: Mapping[str, object]) -> None:
            recovered_parts.append({"part": part, "tile_settings": dict(settings)})

        if tiles:
            try:
                return vae.encode_tiled(
                    image,
                    tile_x=tile_size,
                    tile_y=tile_size,
                    overlap=overlap,
                    tile_t=temporal_size,
                    overlap_t=temporal_overlap,
                )
            except Exception as error:
                importlib.import_module("dinkster_inference.model_management").raise_non_oom(error)
        return vae.encode(image, on_tiled_fallback=tiled_fallback)

    if getattr(vae, "encode_independent_images", False):
        tensor = IMAGE_ENCODING.run(pixels, encode)
    else:
        tensor = encode(materialize_image(pixels))
    if recovered_parts:
        report_log(
            "info",
            "Memory ran out, so this was encoded in tiles. The result can differ slightly.",
            data={"logOnly": True, "parts": recovered_parts},
        )
    return tensor
