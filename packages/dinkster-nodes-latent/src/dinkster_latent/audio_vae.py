"""Native ComfyUI audio VAE nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    initialize_inference_process,
    materialize_audio,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import AUDIO as _AUDIO
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import VAE as _VAE
from dinkster_pack_helpers.latent_description import LatentDescription

from .vae import decode_stream


def _decode_audio(
    vae: Any, samples: object, tile: int | None = None, overlap: int | None = None
) -> dict[str, object]:
    initialize_inference_process()
    samples = cast("Mapping[str, Any]", materialize_latent(samples))
    latent = decode_stream(samples["samples"], "audio")

    if tile is None:
        audio = vae.decode(latent).movedim(-1, 1)
    else:
        audio = vae.decode_tiled(latent, tile_x=tile, tile_y=tile, overlap=overlap).movedim(-1, 1)

    std = audio.std(dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    audio /= std
    sample_rate = samples.get(
        "sample_rate",
        getattr(vae, "audio_sample_rate_output", getattr(vae, "audio_sample_rate", 44100)),
    )
    return {"waveform": audio, "sample_rate": sample_rate}


class VAEEncodeAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.vae_encode_audio",
                display_name="VAE Encode Audio",
                category="model/latent",
                search_terms=("audio to latent",),
                body=(
                    Input("audio", _AUDIO),
                    Input("vae", _VAE),
                    Output("LATENT", _LATENT),
                ),
                occupies=("gpu",),
            ),
            "VAEEncodeAudio",
        )

    @classmethod
    def execute(cls, *, audio: Any, vae: Any) -> Mapping[str, object]:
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
            description["sample_rate"] = int(
                getattr(vae, "audio_sample_rate_output", vae_sample_rate)
            )
        return cls.outputs(LATENT={"samples": samples, "description": description})


class VAEDecodeAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.vae_decode_audio",
                display_name="VAE Decode Audio",
                category="model/latent",
                search_terms=("latent to audio",),
                body=(
                    Input("samples", _LATENT),
                    Input("vae", _VAE),
                    Output("AUDIO", _AUDIO),
                ),
                occupies=("gpu",),
            ),
            "VAEDecodeAudio",
        )

    @classmethod
    def execute(cls, *, samples: object, vae: Any) -> Mapping[str, object]:
        native = getattr(vae, "decode_native", None)
        if native is not None:
            return cls.outputs(AUDIO=native(samples, "audio"))
        return cls.outputs(AUDIO=_decode_audio(vae, samples))


class VAEDecodeAudioTiled(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.vae_decode_audio_tiled",
                display_name="VAE Decode Audio (Tiled)",
                category="model/latent",
                search_terms=("latent to audio",),
                body=(
                    Input("samples", _LATENT),
                    Input("vae", _VAE),
                    Input(
                        "tile_size",
                        _INT,
                        default=512,
                        widget=NumberWidget(min=32, max=8192, step=8),
                    ),
                    Input(
                        "overlap", _INT, default=64, widget=NumberWidget(min=0, max=1024, step=8)
                    ),
                    Output("AUDIO", _AUDIO),
                ),
                occupies=("gpu",),
            ),
            "VAEDecodeAudioTiled",
        )

    @classmethod
    def execute(
        cls, *, samples: object, vae: Any, tile_size: int = 512, overlap: int = 64
    ) -> Mapping[str, object]:
        return cls.outputs(AUDIO=_decode_audio(vae, samples, tile_size, overlap))
