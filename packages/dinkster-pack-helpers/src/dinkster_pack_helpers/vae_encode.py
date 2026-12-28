"""Encode independent pictures in fixed parts and preserve whole temporal inputs."""

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    IndependentImageOperation,
    image_input,
    initialize_inference_process,
    materialize_audio,
    materialize_image,
    report_log,
)

from .latent_description import LatentDescription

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
        part_size = getattr(vae, "encode_image_batch_size", 1)
        operation = (
            IMAGE_ENCODING
            if part_size == 1
            else IndependentImageOperation(part_size=part_size, merge_tail=True)
        )
        tensor = operation.run(pixels, encode)
    else:
        tensor = encode(materialize_image(pixels))
    if recovered_parts:
        report_log(
            "info",
            "Memory ran out, so this was encoded in tiles. The result can differ slightly.",
            data={"logOnly": True, "parts": recovered_parts},
        )
    return tensor


def encode_audio(*, audio: Any, vae: Any) -> dict[str, Any]:
    if audio is None:
        raise ValueError(
            "VAEEncodeAudio: input audio is None (source video may have no audio track)."
        )
    initialize_inference_process()
    source = cast("Mapping[str, Any]", materialize_audio(audio))
    sample_rate = source["sample_rate"]
    vae_sample_rate = getattr(vae, "audio_sample_rate", 44100)
    waveform = source["waveform"]
    if vae_sample_rate != sample_rate:
        inference_audio: Any = importlib.import_module("dinkster_inference.audio")
        waveform = inference_audio.resample(waveform, sample_rate, vae_sample_rate)
    samples = vae.encode(waveform.movedim(1, -1))
    description: LatentDescription = {"kind": "audio"}
    autoencoder: Any = importlib.import_module("dinkster_inference.ldm.audio.autoencoder")
    if isinstance(vae.first_stage_model, autoencoder.AudioOobleckVAE):
        ratio = int(vae.upscale_ratio)
        description["temporal"] = {"axis": 2, "first": ratio, "stride": ratio}
        description["sample_rate"] = int(getattr(vae, "audio_sample_rate_output", vae_sample_rate))
    return {"samples": samples, "description": description}
