"""Audio file admission preserves decoded channel order and PCM scaling."""

import wave
from pathlib import Path

import numpy as np
import pytest
from dinkster_api.v1 import (
    AssetIntegrityError,
    AssetRef,
    digest_file,
)
from dinkster_media.audio.audio_io import LoadAudio


class _Resolver:
    def __init__(self, path: Path) -> None:
        self.path = path

    def resolve(self, digest: str) -> Path:
        return self.path


@pytest.mark.parametrize("node", (LoadAudio,))
@pytest.mark.parametrize("bits", (16, 32))
def test_load_stereo_pcm_and_preview_without_writes(
    tmp_path: Path, node: type[LoadAudio], bits: int
) -> None:
    samples = (
        np.array([[-32768, 1234], [-1, 32767], [0, -16384], [8192, 11]], dtype=np.int16)
        if bits == 16
        else np.array([[-2147483648], [2147483647], [-245689], [902134]], dtype=np.int32)
    )
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(samples.shape[1])
        output.setsampwidth(bits // 8)
        output.setframerate(22050)
        output.writeframes(samples.tobytes())
    original = path.read_bytes()
    ref = AssetRef(digest_file(path), path.name, len(original), resolver=_Resolver(path))
    audio = node.execute(audio=ref)["AUDIO"]
    assert audio["sample_rate"] == 22050
    np.testing.assert_array_equal(
        audio["waveform"], samples.T[None].astype(np.float32) / (2 ** (bits - 1))
    )
    assert node.execute(audio=audio)["AUDIO"] is audio
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    path.write_bytes(original + b"changed")
    with pytest.raises(AssetIntegrityError):
        node.execute(audio=ref)


@pytest.mark.parametrize("file_input", (False, True))
@pytest.mark.parametrize(
    ("start", "duration", "first", "last"),
    ((0.1001875, 0, 801, 16001), (0, 0.0014375, 0, 11), (0.125, 0.25, 1000, 3000)),
)
def test_audio_part_preserves_ffmpeg_sample_boundaries(
    tmp_path: Path, file_input: bool, start: float, duration: float, first: int, last: int
) -> None:
    indices = np.arange(16001, dtype=np.int64)
    samples = np.stack(
        ((indices * 97 + 19) % 60001 - 30000, (indices * 157 + 811) % 59003 - 29501), axis=-1
    ).astype("<i2")
    waveform = samples.T[None].astype(np.float32) / 32768
    audio = {"waveform": waveform, "sample_rate": 8000}
    path = tmp_path / "stereo.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(samples.tobytes())
    ref = AssetRef(digest_file(path), path.name, path.stat().st_size, resolver=_Resolver(path))
    result = LoadAudio.execute(audio=ref if file_input else audio, start=start, duration=duration)
    np.testing.assert_array_equal(result["AUDIO"]["waveform"], waveform[..., first:last])
    assert result["AUDIO"]["sample_rate"] == 8000
    assert result["duration"] == (last - first) / 8000


@pytest.mark.parametrize("node", (LoadAudio,))
def test_file_input_rejects_host_path(
    node: type[LoadAudio],
) -> None:
    with pytest.raises(TypeError, match="AssetRef or LocalAssetRef"):
        node.execute(audio="unbound.wav")
