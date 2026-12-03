"""The unified saver writes playable files from either supported input."""

import json
from pathlib import Path

import av
import numpy as np
import pytest
from dinkster_api.v1 import Record, SlotValue, assemble_video
from dinkster_video.video_save import SaveVideo


@pytest.mark.usefixtures("saved_artifact_context")
def test_save_video_preserves_frames_and_timing_from_images_or_video(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "output"
    output.mkdir()
    snapshot = tmp_path / "mounts.json"
    snapshot.write_text(
        json.dumps(
            {
                "outputMount": "renders",
                "mounts": [{"id": "renders", "root": str(output), "mode": "readwrite"}],
            }
        ),
        encoding="ascii",
    )
    monkeypatch.setenv("DINKSTER_MOUNTS_SNAPSHOT", str(snapshot))
    images = np.zeros((3, 64, 96, 3), dtype=np.float32)
    images[0, :, :, 0] = 0.75
    images[1, :, :, 1] = 0.5
    images[2, :, :, 2] = 0.25
    video = assemble_video(images, fps=6)
    for name, extension, expected_codec in (
        ("auto", "mp4", "h264"),
        ("h264", "mp4", "h264"),
        ("h265", "mp4", "hevc"),
        ("av1", "webm", "av1"),
        ("vp9", "webm", "vp9"),
        ("prores", "mov", "prores"),
    ):
        for kind, value, options in (("images", images, {"fps": 6.0}), ("video", video, {})):
            result = SaveVideo.execute(
                video=SlotValue(kind, value, options),
                codec=Record(name, {}),
                filename_prefix=f"{name}-{kind}",
            )
            assert result["result"] is value
            path = next(output.glob(f"{name}-{kind}_*.{extension}"))
            with av.open(path) as container:
                stream = container.streams.video[0]
                assert stream.codec_context.codec.canonical_name == expected_codec
                assert (stream.width, stream.height, float(stream.average_rate)) == (96, 64, 6.0)
                frames = np.stack(
                    [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
                )
            np.testing.assert_allclose(frames / 255, images, atol=0.035, rtol=0)
