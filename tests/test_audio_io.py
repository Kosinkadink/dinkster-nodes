"""Audio fixtures and unchanged generator and preview behavior."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from dinkster_api.v1 import Record
from dinkster_assets import AssetRef, MountSnapshotResolver
from dinkster_audio.audio_generators import EmptyAudio
from dinkster_audio.audio_io import PreviewAudio
from dinkster_schema.reporting import capture_saved_artifacts


def _sine(
    samples: int = 44_100, sample_rate: int = 44_100, channels: int = 2, batch: int = 1
) -> dict[str, object]:
    timeline = np.arange(samples, dtype=np.float32) / sample_rate
    tone = np.sin(2 * np.pi * 440 * timeline, dtype=np.float32)
    clip = np.stack([tone * (1.0 - 0.5 * index) for index in range(channels)])
    waveform = np.stack([clip * (index + 1) / batch for index in range(batch)])
    return {"waveform": np.ascontiguousarray(waveform), "sample_rate": sample_rate}


def _mount(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    root = tmp_path / "out"
    root.mkdir()
    index = root / ".dinkster-asset-index.json"
    index.write_text("{}", "utf-8")
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "mounts": [
                    {
                        "id": "comfy-output",
                        "root": str(root),
                        "index": str(index),
                        "mode": "readwrite",
                    }
                ]
            }
        ),
        "utf-8",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    return root, snapshot


def _bound(ref: AssetRef, snapshot: Path) -> AssetRef:
    return AssetRef(
        ref.digest,
        ref.name,
        ref.size,
        ref.media_type,
        ref.virtual_path,
        MountSnapshotResolver(snapshot),
    )


def _save(node: type[Any], *, audio: object, **kwargs: object) -> list[AssetRef]:
    with capture_saved_artifacts() as claims:
        result = node.execute(audio=audio, format=Record("flac", {}), **kwargs)
    assert result["audio"] is audio
    return [AssetRef.from_wire(claim) for claim in claims]


def test_empty_audio_matches_declared_sample_count_and_layout() -> None:
    result = cast(
        "dict[str, Any]",
        EmptyAudio.execute(duration=1.5, sample_rate=8_000, channels=1)["AUDIO"],
    )
    waveform = np.asarray(result["waveform"])
    assert waveform.shape == (1, 1, 12_000)
    assert waveform.dtype == np.float32
    assert not waveform.any()
    assert result["sample_rate"] == 8_000
    half_sample = cast(
        "dict[str, Any]", EmptyAudio.execute(duration=0.25, sample_rate=2, channels=2)["AUDIO"]
    )
    assert cast(np.ndarray, half_sample["waveform"]).shape == (1, 2, 0)
    surround = cast(
        "dict[str, Any]", EmptyAudio.execute(duration=0.5, sample_rate=8000, channels=6)["AUDIO"]
    )
    assert cast(np.ndarray, surround["waveform"]).shape == (1, 6, 4000)


def test_preview_passes_audio_through_and_rejects_absent_audio() -> None:
    audio = _sine(samples=64)
    result = PreviewAudio.execute(audio=audio)
    assert result["audio"] is audio
    with pytest.raises(ValueError, match="input audio is None"):
        PreviewAudio.execute(audio=None)
