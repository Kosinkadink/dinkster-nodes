from __future__ import annotations

import io

import numpy as np
from dinkster_api.v1 import (
    Record,
    assemble_video,
    disassemble_video,
    save_video_stream,
    video_from_source,
)
from dinkster_media.video.video_edits import TrimVideo


def test_trim_video_keeps_the_frames_worked_out_by_hand() -> None:
    # Twelve frames at 4 fps, each one grey level brighter than the last.
    levels = np.arange(12, dtype=np.uint8) * 20
    images = np.broadcast_to(levels[:, None, None, None], (12, 16, 16, 3)).copy()
    encoded = io.BytesIO()
    save_video_stream(assemble_video(images, fps=4), encoded, container="mkv", codec="ffv1")
    video = video_from_source(encoded.getvalue())

    def kept(unit: Record, *after: Record) -> list[int]:
        trimmed = TrimVideo.execute(video=video, unit=unit)["video"]
        for later in after:
            trimmed = TrimVideo.execute(video=trimmed, unit=later)["video"]
        frames = disassemble_video(trimmed)["images"]
        return [round(float(np.asarray(frame).mean()) / 20) for frame in frames]

    # Frames 2 to 5.
    assert kept(Record("frames", {"start_frame": 2, "frame_count": 4})) == [2, 3, 4, 5]
    # 0.5 s in at 4 fps is frame 2; duration 0 keeps the rest.
    assert kept(Record("time", {"start_time": 0.5, "duration": 0.0})) == list(range(2, 12))
    # Not strict, a count past the end keeps what is there.
    assert kept(Record("frames", {"start_frame": 9, "frame_count": 10})) == [9, 10, 11]
    # A second trim works within what the first kept: frame 1 of frames 2 to
    # 5 to their end, and the last half second of them.
    first = Record("frames", {"start_frame": 2, "frame_count": 4})
    assert kept(first, Record("frames", {"start_frame": 1, "frame_count": 0})) == [3, 4, 5]
    assert kept(first, Record("time", {"start_time": -0.5, "duration": 0.0})) == [4, 5]
