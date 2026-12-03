"""Recorded edits change metadata without extracting a picture batch."""

import numpy as np
from dinkster_api.v1 import assemble_video, edit_video
from dinkster_video.video_info import VideoInfo


def test_video_info_reads_edited_timing_size_and_sound() -> None:
    value = assemble_video(
        np.zeros((12, 8, 14, 3), dtype=np.float32),
        fps=6,
        bit_depth="10",
        color_space="HDR",
        audio={"waveform": np.zeros((1, 1, 96000), dtype=np.float32), "sample_rate": 48000},
    )
    value = edit_video(value, {"trim": {"start_time": 0.5, "duration": 1}})
    value = edit_video(value, {"crop": {"x": 2, "y": 0, "width": 10, "height": 6}})
    assert VideoInfo.execute(video=value) == {
        "fps": 6.0,
        "frame_count": 6,
        "duration": 1.0,
        "width": 10,
        "height": 6,
        "has_audio": True,
        "bit_depth": 10,
        "color_space": "HDR",
    }
