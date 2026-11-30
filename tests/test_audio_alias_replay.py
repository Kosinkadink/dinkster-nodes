"""Execute first-party advanced audio saves against pinned source receipts.

MP3 encoding compares exact bytes within one codec build; decoding separately
compares fixed source-minted files against their recorded PCM samples.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dinkster_api.v1 import Record
from dinkster_assets import (
    AssetRef,
    AssetVault,
    digest_bytes,
)
from dinkster_audio.audio_io import LoadAudio
from dinkster_audio.audio_save import SaveAudioAdvanced
from dinkster_values.audio_codec import audio_window, effective_audio_facts

from tests.test_audio_io import _bound, _mount, _save
from tools.gen_audio_alias_receipts import encode_contract

ROOT = Path(__file__).resolve().parents[1]
RECEIPTS = json.loads((ROOT / "tests/goldens/audio_aliases_b78cec87.json").read_text("utf-8"))


def _audio(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "sample_rate": record["sample_rate"],
        "waveform": np.frombuffer(base64.b64decode(record["data"]), dtype="<f4")
        .reshape(record["shape"])
        .copy(),
    }


def _mp3_source(ref: AssetRef, recorded: dict[str, Any], tmp_path: Path) -> AssetRef:
    assert ref.read_bytes() == encode_contract(recorded["contract"], recorded["submitted"])
    data = base64.b64decode(recorded["data"])
    vault = AssetVault(tmp_path / "source")
    digest = digest_bytes(data)
    with vault.writer(digest) as writer:
        writer.write(data)
        writer.commit()
    return AssetRef(digest, "source.mp3", len(data), "audio/mpeg", resolver=vault)


@pytest.mark.parametrize("case", RECEIPTS["saveCases"])
def test_advanced_save_replay(
    case: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, snapshot = _mount(tmp_path, monkeypatch)
    audio = _audio(RECEIPTS["saveInput"])
    original = audio["waveform"].copy()
    refs = _save(
        SaveAudioAdvanced,
        audio=audio,
        format=Record(
            case["format"], {} if case["format"] == "flac" else {"quality": case["quality"]}
        ),
        filename_prefix="aliases/receipt",
        mount="comfy-output",
    )
    np.testing.assert_array_equal(audio["waveform"], original)
    assert len(refs) == len(case["outputs"]) == 2
    for batch, (ref, expected) in enumerate(zip(refs, case["outputs"], strict=True)):
        ref = _bound(ref, snapshot)
        assert ref.name.startswith("receipt")
        assert (root / "aliases" / ref.name).is_file()
        if case["format"] == "mp3":
            assert len(case["encoded"]) == len(refs)
            ref = _mp3_source(ref, case["encoded"][batch], tmp_path)
        actual = LoadAudio.execute(audio=ref)["AUDIO"]
        facts = effective_audio_facts(actual)
        assert facts["frames"] == expected["shape"][-1]
        assert facts["sample_rate"] == expected["sample_rate"]
        waveform = audio_window(actual, 0, expected["shape"][-1])["waveform"]
        assert waveform.shape == tuple(expected["shape"])
        if case["format"] == "opus":
            # Reuse the existing libopus-version/resampler bound, without widening it.
            np.testing.assert_allclose(waveform, _audio(expected)["waveform"], rtol=0, atol=0.05)
        elif case["format"] == "mp3":
            # av18.1.1 Linux decodes all six stored MP3 cases with zero error.
            # Compare PCM, not codec binary identities; allow float roundoff.
            np.testing.assert_allclose(waveform, _audio(expected)["waveform"], rtol=1e-6, atol=1e-7)
        else:
            np.testing.assert_array_equal(waveform, _audio(expected)["waveform"])
