"""Audio editing returns measured samples and timing."""

import json
import wave
from pathlib import Path

import av
import numpy as np
import pytest
import torch
from dinkster_api.v1 import AssetError, AssetRef, Item, Members, Record, digest_file
from dinkster_media.audio.audio_edit import AudioInfo, FitAudioToLength, JoinAudio, TrimAudio
from dinkster_media.audio.audio_io import LoadAudio
from dinkster_media.audio.audio_save import SaveAudio
from dinkster_schema.reporting import capture_saved_artifacts


def _audio(values: list[float], rate: int = 8) -> dict[str, object]:
    return {"waveform": torch.tensor([[values]]), "sample_rate": rate}


def test_audio_info_measures_samples_and_video_duration() -> None:
    result = AudioInfo.execute(audio=_audio([0.0, -0.75, 0.25, 0.5, 0.1]), fps=7)
    assert result == {
        "duration": 0.625,
        "sample_rate": 8,
        "channels": 1,
        "peak": 0.75,
        "silent": False,
        "frames": 5,
    }
    assert AudioInfo.execute(audio=_audio([0.0, 0.0]))["silent"] is True


def test_fit_audio_pads_loops_and_trims_without_stretching() -> None:
    audio = _audio([0.25, -0.5, 0.75])
    for method, length, expected in (
        ("pad", 5, [0.25, -0.5, 0.75, 0, 0]),
        ("loop", 5, [0.25, -0.5, 0.75, 0.25, -0.5]),
        ("trim", 2, [0.25, -0.5]),
        ("trim", 5, [0.25, -0.5, 0.75]),
        ("pad", 2, [0.25, -0.5, 0.75]),
    ):
        result = FitAudioToLength.execute(
            audio=audio,
            by=Record(method, {}),
            unit=Record("frames", {"frame_count": length, "fps": 8}),
        )["audio"]
        torch.testing.assert_close(result["waveform"], torch.tensor([[expected]]))


def test_trim_audio_uses_seconds_or_frames_and_negative_start() -> None:
    audio = _audio([0.0, 0.25, 0.5, 0.75, -0.25, -0.5])
    for unit in (
        Record("seconds", {"start": -0.5, "length": 0.25}),
        Record("frames", {"start_frame": -2, "frame_count": 1, "fps": 4}),
    ):
        result = TrimAudio.execute(audio=audio, unit=unit)["audio"]
        torch.testing.assert_close(result["waveform"], torch.tensor([[[0.5, 0.75]]]))


def test_join_audio_keeps_input_order_gap_and_crossfade() -> None:
    clips = Members(
        (
            Item("audio1", _audio([0.0, 0.5, 1.0])),
            Item("audio2", _audio([-0.5, -1.0])),
            Item("audio3", _audio([0.25])),
        )
    )
    joined = JoinAudio.execute(clips=clips, gap=0.125)["audio"]
    torch.testing.assert_close(
        joined["waveform"], torch.tensor([[[0.0, 0.5, 1.0, 0.0, -0.5, -1.0, 0.0, 0.25]]])
    )
    faded = JoinAudio.execute(clips=Members(clips[:2]), crossfade=0.25)["audio"]
    torch.testing.assert_close(faded["waveform"], torch.tensor([[[0.0, 1 / 6, -1 / 3]]]))


def test_load_audio_decodes_only_selected_sample_range(tmp_path: Path) -> None:
    path = tmp_path / "source.wav"
    pcm = np.arange(32_000, dtype=np.int16).reshape(-1, 2)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(8000)
        output.writeframes(pcm.tobytes())

    class Resolver:
        def resolve(self, digest: str) -> Path:
            return path

    ref = AssetRef(digest_file(path), path.name, path.stat().st_size, resolver=Resolver())
    result = LoadAudio.execute(audio=ref, start=0.625, duration=0.125)
    np.testing.assert_array_equal(
        result["AUDIO"]["waveform"], pcm[5000:6000].T[None].astype(np.float32) / 32768
    )
    assert result["duration"] == 0.125

    path = tmp_path / "source.mp3"
    rate = 48000
    time = np.arange(rate * 3, dtype=np.float32) / rate
    samples = (0.4 * np.sin(time * (500 + 130 * time))).reshape(1, -1)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libmp3lame", rate=rate, layout="mono")
        stream.bit_rate = 128000
        frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
        frame.sample_rate = rate
        container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    with av.open(str(path)) as container:
        expected = np.concatenate([f.to_ndarray() for f in container.decode(audio=0)], axis=-1)
    ref = AssetRef(digest_file(path), path.name, path.stat().st_size, resolver=Resolver())
    for start, duration in ((0, 0.01), (0, 0.05), (0.04, 0.02), (0.5, 0.05), (2.3, 0.05)):
        result = LoadAudio.execute(audio=ref, start=start, duration=duration)
        first = round(start * rate)
        np.testing.assert_allclose(
            result["AUDIO"]["waveform"][0],
            expected[:, first : first + round(duration * rate)],
            atol=1e-7,
            rtol=0,
        )
        assert result["duration"] == duration


def test_save_audio_writes_selected_codec_and_wav_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "out"
    output.mkdir()
    index = output / ".dinkster-asset-index.json"
    index.write_text("{}")
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "mounts": [
                    {"id": "out", "root": str(output), "index": str(index), "mode": "readwrite"}
                ]
            }
        )
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    samples = torch.linspace(-0.75, 0.75, 17031).reshape(1, 1, -1)
    for kind, fields, codec in (
        ("flac", {}, "flac"),
        ("mp3", {"quality": "128k"}, "mp3float"),
        ("opus", {"quality": "96k"}, "opus"),
        ("wav", {"bit_depth": "16"}, "pcm_s16le"),
        ("wav", {"bit_depth": "24"}, "pcm_s24le"),
        ("wav", {"bit_depth": "32 float"}, "pcm_f32le"),
    ):
        with capture_saved_artifacts() as saved:
            SaveAudio.execute(
                audio={"waveform": samples, "sample_rate": 48000},
                format=Record(kind, fields),
                mount="out",
                filename_prefix="tone",
            )
        assert len(saved) == 1
        path = output / saved[0]["name"]
        with av.open(str(path)) as container:
            assert container.streams.audio[0].codec_context.name == codec
            decoded = np.concatenate([f.to_ndarray() for f in container.decode(audio=0)], axis=-1)
            assert decoded.size >= samples.numel()
            if kind == "wav" and fields["bit_depth"] == "32 float":
                np.testing.assert_allclose(decoded, samples.numpy()[0], atol=1e-7)
                limit = path.stat().st_size - 1
                monkeypatch.setattr("dinkster_media.audio.audio_save._AUDIO_LIMIT", limit)
                with (
                    capture_saved_artifacts() as refused,
                    pytest.raises(AssetError, match=str(limit)),
                ):
                    SaveAudio.execute(
                        audio={"waveform": samples, "sample_rate": 48000},
                        format=Record(kind, fields),
                        mount="out",
                        filename_prefix="overflow",
                    )
                assert not refused and not list(output.glob("overflow*"))
