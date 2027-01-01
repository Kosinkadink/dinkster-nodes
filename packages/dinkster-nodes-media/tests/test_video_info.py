"""Recorded edits change metadata without extracting a picture batch."""

from io import BytesIO

import numpy as np
from dinkster_api.v1 import ABSENT, assemble_video, edit_video, save_video_stream, video_from_source
from dinkster_media.video.video_info import VideoInfo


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
        "source_fps": ABSENT,
        "source_frame_count": ABSENT,
        "source_duration": ABSENT,
        "source_width": ABSENT,
        "source_height": ABSENT,
    }
    encoded = BytesIO()
    save_video_stream(
        assemble_video(np.zeros((12, 8, 14, 3), dtype=np.uint8), fps=6),
        encoded,
        container="mp4",
        codec="h264",
        source_components=True,
    )
    file = video_from_source(encoded.getvalue())
    edited = edit_video(file, {"trim": {"start_time": 0.5, "duration": 1}})
    edited = edit_video(edited, {"crop": {"x": 2, "y": 0, "width": 10, "height": 6}})
    edited = edit_video(edited, {"frames": {"fps": 3, "frame_count": 2}})
    info = VideoInfo.execute(video=edited)
    assert (info["fps"], info["frame_count"], info["duration"]) == (3, 2, 2 / 3)
    assert (info["width"], info["height"]) == (10, 6)
    assert (info["source_fps"], info["source_frame_count"], info["source_duration"]) == (6, 12, 2)
    assert (info["source_width"], info["source_height"]) == (14, 8)
