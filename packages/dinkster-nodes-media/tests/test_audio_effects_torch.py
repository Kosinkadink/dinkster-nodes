"""CPU behavior for native ComfyUI audio effect nodes."""

from __future__ import annotations

import torch
from dinkster_api.v1 import (
    AUDIO_TYPE,
    TypeExpr,
)
from dinkster_media.audio.audio_effects import AudioEqualizer3Band

_AUDIO = TypeExpr.concrete(AUDIO_TYPE)


def _audio(values: list[list[list[float]]], rate: int = 8) -> dict[str, object]:
    return {
        "waveform": torch.tensor(values, dtype=torch.float64),
        "sample_rate": rate,
        "extra": object(),
    }


def _equalize(audio: object, **gains: object) -> object:
    return AudioEqualizer3Band.execute(
        audio=audio,
        low_gain_dB=gains.get("low_gain_dB", 0.0),
        low_freq=100,
        mid_gain_dB=gains.get("mid_gain_dB", 0.0),
        mid_freq=2,
        mid_q=0.9,
        high_gain_dB=gains.get("high_gain_dB", 0.0),
        high_freq=3,
    )["AUDIO"]


def test_equalizer_uses_pinned_dsp_in_source_order_and_preserves_source() -> None:
    audio = _audio(
        [
            [[0.1, -0.2, 0.3, -0.4], [0.4, -0.3, 0.2, -0.1]],
            [[-0.2, 0.1, -0.4, 0.3], [0.3, -0.4, 0.1, -0.2]],
        ]
    )
    original = audio["waveform"].clone()
    assert AudioEqualizer3Band.execute(
        audio=None,
        low_gain_dB=1.0,
        low_freq=100,
        mid_gain_dB=0.0,
        mid_freq=2,
        mid_q=0.9,
        high_gain_dB=0.0,
        high_freq=3,
    ) == {"AUDIO": None}
    zero = _equalize(audio)
    assert zero["waveform"] is not audio["waveform"]
    assert torch.equal(zero["waveform"], original)
    import dinkster_inference.audio as filters

    expected = filters.bass_biquad(original.clone(), 8, gain=3.0, central_freq=100.0, Q=0.707)
    expected = filters.equalizer_biquad(expected, 8, center_freq=2.0, gain=-2.0, Q=0.9)
    expected = filters.treble_biquad(expected, 8, gain=1.5, central_freq=3.0, Q=0.707)
    actual = _equalize(audio, low_gain_dB=3.0, mid_gain_dB=-2.0, high_gain_dB=1.5)
    assert set(actual) == {"waveform", "sample_rate"}
    assert actual["sample_rate"] == 8
    assert actual["waveform"].dtype is torch.float64
    assert actual["waveform"].device.type == "cpu"
    assert torch.equal(actual["waveform"], expected)
    assert torch.equal(audio["waveform"], original)
    empty = _audio([[[]]])
    assert _equalize(empty) is empty
