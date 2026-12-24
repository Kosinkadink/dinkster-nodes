"""Native ComfyUI audio duration trimming and equalization nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    initialize_inference_process,
    materialize_audio,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import AUDIO as _AUDIO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT


class AudioEqualizer3Band(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.audio.audio_equalizer3_band",
            display_name="Audio Equalizer (3-Band)",
            category="audio",
            body=(
                Input("audio", _AUDIO),
                Input(
                    "low_gain_dB",
                    _FLOAT,
                    default=0.0,
                    widget=NumberWidget(min=-24.0, max=24.0, step=0.1),
                    tooltip="Gain for Low frequencies (Bass)",
                ),
                Input(
                    "low_freq",
                    _INT,
                    default=100,
                    widget=NumberWidget(min=20, max=500),
                    tooltip="Cutoff frequency for Low shelf",
                ),
                Input(
                    "mid_gain_dB",
                    _FLOAT,
                    default=0.0,
                    widget=NumberWidget(min=-24.0, max=24.0, step=0.1),
                    tooltip="Gain for Mid frequencies",
                ),
                Input(
                    "mid_freq",
                    _INT,
                    default=1000,
                    widget=NumberWidget(min=200, max=4000),
                    tooltip="Center frequency for Mids",
                ),
                Input(
                    "mid_q",
                    _FLOAT,
                    default=0.707,
                    widget=NumberWidget(min=0.1, max=10.0, step=0.1),
                    tooltip="Q factor (bandwidth) for Mids",
                ),
                Input(
                    "high_gain_dB",
                    _FLOAT,
                    default=0.0,
                    widget=NumberWidget(min=-24.0, max=24.0, step=0.1),
                    tooltip="Gain for High frequencies (Treble)",
                ),
                Input(
                    "high_freq",
                    _INT,
                    default=5000,
                    widget=NumberWidget(min=1000, max=15000),
                    tooltip="Cutoff frequency for High shelf",
                ),
                Output("AUDIO", _AUDIO),
            ),
        )
        return with_identity_replacement(schema, "AudioEqualizer3Band")

    @classmethod
    def execute(
        cls,
        *,
        audio: Any,
        low_gain_dB: float,
        low_freq: int,
        mid_gain_dB: float,
        mid_freq: int,
        mid_q: float,
        high_gain_dB: float,
        high_freq: int,
    ) -> Mapping[str, object]:
        if audio is None:
            return cls.outputs(AUDIO=None)
        initialize_inference_process()
        audio = materialize_audio(audio)
        waveform = audio["waveform"]
        sample_rate = audio["sample_rate"]
        if waveform.shape[-1] == 0:
            return cls.outputs(AUDIO=audio)
        equalized = waveform.clone()
        filters = importlib.import_module("dinkster_inference.audio")
        if low_gain_dB != 0:
            equalized = filters.bass_biquad(
                equalized, sample_rate, gain=low_gain_dB, central_freq=float(low_freq), Q=0.707
            )
        if mid_gain_dB != 0:
            equalized = filters.equalizer_biquad(
                equalized, sample_rate, center_freq=float(mid_freq), gain=mid_gain_dB, Q=mid_q
            )
        if high_gain_dB != 0:
            equalized = filters.treble_biquad(
                equalized, sample_rate, gain=high_gain_dB, central_freq=float(high_freq), Q=0.707
            )
        return cls.outputs(AUDIO={"waveform": equalized, "sample_rate": sample_rate})


AUDIO_EFFECT_NODES = (AudioEqualizer3Band,)
