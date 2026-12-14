from __future__ import annotations

import importlib
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, cast

from dinkster_api.v1 import (
    AUDIO_TYPE,
    CORE_FLOAT,
    CORE_INT,
    LATENT_TYPE,
    VAE_TYPE,
    Formula,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_latent.audio_vae import VAEEncodeAudio
from dinkster_pack_helpers.latent_description import LatentDescription, TemporalPacking

_AUDIO = TypeExpr.concrete(AUDIO_TYPE)

_LATENT = TypeExpr.concrete(LATENT_TYPE)

_VAE = TypeExpr.concrete(VAE_TYPE)


def _describe_audio_latent(latent: Mapping[str, Any], audio_vae: Any) -> dict[str, Any]:
    first_stage = audio_vae.first_stage_model
    audio_models = importlib.import_module("dinkster_inference.ldm.lightricks.vae.audio_vae")
    if not isinstance(first_stage, audio_models.AudioVAE):
        return dict(latent)
    vocoder = first_stage.vocoder
    vocoders = importlib.import_module("dinkster_inference.ldm.lightricks.vocoders.vocoder")
    if isinstance(vocoder, vocoders.VocoderWithBWE):
        rate = Fraction(int(vocoder.output_sample_rate), int(vocoder.input_sample_rate))
        vocoder = vocoder.vocoder
    else:
        rate = Fraction(1)

    scale, offset = 1, 0
    for upsample in vocoder.ups:
        stride = int(upsample.stride[0])
        scale *= stride
        offset = (
            (offset - 1) * stride
            - 2 * int(upsample.padding[0])
            + int(upsample.dilation[0]) * (int(upsample.kernel_size[0]) - 1)
            + int(upsample.output_padding[0])
            + 1
        )

    shape = list(latent["samples"].shape)
    cells = shape[2]
    shape[2] = 1
    first_mel = first_stage.target_shape_from_latents(shape)[2]
    shape[2] = 2
    stride_mel = first_stage.target_shape_from_latents(shape)[2] - first_mel
    first = (first_mel * scale + offset) * rate
    stride = stride_mel * scale * rate
    temporal: TemporalPacking = {"axis": 2}
    if first.denominator == stride.denominator == 1:
        temporal.update(first=int(first), stride=int(stride))
    else:
        # BWE crops to the integer output length after converting the sample rate.
        ends = [0, *(int(first + index * stride) for index in range(cells))]
        temporal["sizes"] = [end - start for start, end in zip(ends, ends[1:], strict=False)]
    description: LatentDescription = {
        "kind": "audio",
        "temporal": temporal,
        "sample_rate": int(first_stage.output_sample_rate),
    }
    return {**latent, "description": description}


class LTXVAudioVAEEncode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_audio_vae_encode",
            display_name="LTXV Audio VAE Encode",
            category="model/latent/ltxv",
            body=(
                Input("audio", _AUDIO, tooltip="The audio to be encoded."),
                Input(
                    "audio_vae",
                    _VAE,
                    tooltip="The Audio VAE model to use for encoding.",
                ),
                Output(
                    "LATENT",
                    _LATENT,
                    label="audio latent",
                    declared_facts={"latent_kind": Formula('"audio"')},
                ),
            ),
        )
        return with_identity_replacement(schema, "LTXVAudioVAEEncode")

    @classmethod
    def execute(cls, *, audio: Any, audio_vae: Any) -> Mapping[str, object]:
        latent = cast(
            "Mapping[str, Any]", VAEEncodeAudio.execute(audio=audio, vae=audio_vae)["LATENT"]
        )
        return cls.outputs(LATENT=_describe_audio_latent(latent, audio_vae))


class LTXVAudioVAEDecode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_audio_vae_decode",
            display_name="LTXV Audio VAE Decode",
            category="model/latent/ltxv",
            body=(
                Input("samples", _LATENT, tooltip="The latent to be decoded."),
                Input(
                    "audio_vae",
                    _VAE,
                    tooltip="The Audio VAE model used for decoding the latent.",
                ),
                Output("AUDIO", _AUDIO),
            ),
        )
        return with_identity_replacement(schema, "LTXVAudioVAEDecode")

    @classmethod
    def execute(cls, *, samples: object, audio_vae: Any) -> Mapping[str, object]:
        initialize_inference_process()
        latent = cast("Mapping[str, Any]", materialize_latent(samples))["samples"]
        if isinstance(latent, MultiStreamLatent):
            streams = cast("MultiStreamLatent[Any]", latent)
            if "audio" not in streams.roles:
                raise ValueError("LTXV Audio VAE Decode needs an audio stream.")
            latent = streams.by_role("audio")
        elif latent.is_nested:
            latent = latent.unbind()[-1]
        audio = audio_vae.decode(latent).movedim(-1, 1).to(latent.device)
        return cls.outputs(
            AUDIO={
                "waveform": audio,
                "sample_rate": int(audio_vae.first_stage_model.output_sample_rate),
            }
        )


class LTXVEmptyLatentAudio(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.ltx.ltxv_empty_latent_audio",
            display_name="Empty LTXV Latent Audio",
            category="model/latent/ltxv",
            body=(
                Input(
                    "frames_number",
                    TypeExpr.concrete(CORE_INT),
                    default=97,
                    widget=NumberWidget(min=1, max=1000, step=1, display="number"),
                    tooltip="Number of frames.",
                ),
                Input(
                    "frame_rate",
                    TypeExpr.union(CORE_FLOAT, CORE_INT),
                    default=25.0,
                    widget=NumberWidget(min=1.0, max=1000.0, step=0.01, display="number"),
                    tooltip="Number of frames per second.",
                ),
                Input(
                    "batch_size",
                    TypeExpr.concrete(CORE_INT),
                    default=1,
                    widget=NumberWidget(min=1, max=4096, display="number"),
                    tooltip="The number of latent audio samples in the batch.",
                ),
                Input(
                    "audio_vae",
                    _VAE,
                    tooltip="The Audio VAE model to get configuration from.",
                ),
                Output("LATENT", _LATENT, declared_facts={"latent_kind": Formula('"audio"')}),
            ),
        )
        return with_identity_replacement(schema, "LTXVEmptyLatentAudio")

    @classmethod
    def execute(
        cls, *, frames_number: int, frame_rate: float, batch_size: int, audio_vae: Any
    ) -> Mapping[str, object]:
        assert audio_vae is not None, "Audio VAE model is required"
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        first_stage = audio_vae.first_stage_model
        latent = torch.zeros(
            (
                batch_size,
                audio_vae.latent_channels,
                first_stage.num_of_latents_from_frames(frames_number, frame_rate),
                first_stage.latent_frequency_bins,
            ),
            device=management.intermediate_device(),
        )
        return cls.outputs(
            LATENT=_describe_audio_latent({"samples": latent, "type": "audio"}, audio_vae)
        )
