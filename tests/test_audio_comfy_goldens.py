"""Empty Audio retains its pinned sample counts and rates."""

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
from dinkster_media.audio.audio_generators import EmptyAudio

_CASES = json.loads(
    (Path(__file__).parent / "goldens" / "audio_io_e20d433a.json").read_text("utf-8")
)["cases"]


def test_empty_audio_matches_pinned_shapes_and_rates() -> None:
    for case in cast("list[dict[str, Any]]", _CASES["empty_audio"]):
        result = EmptyAudio.execute(
            duration=case["duration"],
            sample_rate=case["sampleRate"],
            channels=case["channels"],
        )
        value = cast("dict[str, Any]", result["AUDIO"])
        waveform = np.asarray(value["waveform"])
        assert list(waveform.shape) == case["shape"]
        assert value["sample_rate"] == case["outputRate"]
        assert not bool(waveform.any())
