from typing import Any, cast

import numpy as np
import pytest
from dinkster_api.v1 import ABSENT, MultiStreamLatent, assemble_video
from dinkster_media.image.measurements import (
    Difference,
    MeasureAudio,
    MeasureImages,
    MeasureLatents,
    MeasureMasks,
    MeasureNumbers,
    MeasureVideo,
)


def test_image_metrics_use_sub_byte_alpha_without_broadcasting() -> None:
    a = np.zeros((2, 1, 1, 4), dtype=np.float32)
    b = a.copy()
    b[1, 0, 0, 3] = 1 / 1024
    np.testing.assert_array_equal(Difference.execute(a=a, b=b)["difference"], b)
    result = MeasureImages.execute(a=a, b=b)
    assert result["mean_error"] == 1 / 8192
    assert result["psnr_db"] == pytest.approx(69.236899, abs=1e-5)
    assert MeasureImages.execute(a=a, b=a)["psnr_db"] is ABSENT
    with pytest.raises(ValueError, match="shapes"):
        Difference.execute(a=a, b=b[:1])


def test_mask_threshold_does_not_change_soft_output() -> None:
    a = np.array([[[0.5, 0.25, 1.0]]])
    b = np.array([[[0.5, 0.75, 0.0]]])
    result = MeasureMasks.execute(a=a, b=b)
    assert result["iou"] == 1 / 3 and result["dice"] == 0.5
    np.testing.assert_array_equal(result["difference"], [[[0, 0.5, 1]]])
    assert MeasureMasks.execute(a=a * 0, b=b * 0)["dice"] == 1
    assert MeasureMasks.execute(a=a * 0, b=b)["iou"] == 0


def test_video_worst_time_and_rate() -> None:
    a = np.zeros((3, 2, 2, 3), dtype=np.float32)
    b = a.copy()
    b[1:] = 0.75
    left = assemble_video(a, fps=4)
    result = MeasureVideo.execute(a=left, b=assemble_video(b, fps=4))
    assert result["frame_errors"] == [0, 0.75, 0.75]
    assert result["mean_error"] == 0.5 and result["worst_seconds"] == 0.25
    with pytest.raises(ValueError, match="fps"):
        MeasureVideo.execute(a=left, b=assemble_video(b, fps=5))


def test_video_offsets_are_checked_before_timestamps_rebase() -> None:
    video = assemble_video(np.zeros((4, 2, 2, 3), dtype=np.float32), fps=4)
    a, b = [
        {**video, "edits": [{"frames": {"start_frame": start, "frame_count": 2}}]}
        for start in (0, 1)
    ]
    with pytest.raises(ValueError, match="offsets"):
        MeasureVideo.execute(a=a, b=b)
    first = {**video, "edits": [{"concat": [a]}]}
    second = {**video, "edits": [{"concat": [b]}]}
    with pytest.raises(ValueError, match="offsets"):
        MeasureVideo.execute(a=first, b=second)
    assert MeasureVideo.execute(a=second, b=second)["frame_errors"] == [0.0] * 6


def test_audio_residual_is_signed_and_unclipped() -> None:
    a = {"waveform": np.array([[[-1, 0.5]]], dtype=np.float32), "sample_rate": 48000}
    b = {**a, "waveform": np.array([[[1, 0]]], dtype=np.float32)}
    result = MeasureAudio.execute(a=a, b=b)
    np.testing.assert_array_equal(cast(Any, result["residual"])["waveform"], [[[-2, 0.5]]])
    assert result["peak"] == 2 and result["rms"] == pytest.approx(2.125**0.5)
    for field, value in (("sample_rate", 44100), ("offset_samples", 1)):
        with pytest.raises(ValueError, match=field):
            MeasureAudio.execute(a=a, b={**b, field: value})


def test_tolerance_includes_boundary_and_tracks_worst_stream() -> None:
    result = MeasureNumbers.execute(a=[1, 0], b=[-1, 0], tolerance=2)
    assert result["cosines"] == [-1] and result["passed"] is True
    a = MultiStreamLatent.from_pairs([("picture", [1.0]), ("sound", [0.0])])
    b = a.replace("sound", [0.01])
    result = MeasureLatents.execute(a={"samples": a}, b={"samples": b}, tolerance=0.001)
    assert result["max_errors"] == [0, 0.01]
    assert result["worst_stream"] == "sound" and result["passed"] is False
