from __future__ import annotations

import io

import numpy as np
import pytest
from dinkster_api.v1 import (
    Record,
    assemble_video,
    disassemble_video,
    save_video_stream,
    video_from_source,
)
from dinkster_media.video.video_edits import TrimVideo


@pytest.mark.parametrize("encoded", [False, True])
def test_trim_overrun_keeps_only_the_tail_unless_strict(encoded: bool) -> None:
    levels = np.arange(12, dtype=np.uint8) * 20
    video = assemble_video(
        np.broadcast_to(levels[:, None, None, None], (12, 16, 16, 3)).copy(), fps=24
    )
    if encoded:
        stream = io.BytesIO()
        save_video_stream(video, stream, container="mp4")
        video = video_from_source(stream.getvalue())

    def kept(unit: Record, strict: bool) -> list[int]:
        result = TrimVideo.execute(video=video, unit=unit, strict_duration=strict)
        frames = disassemble_video(result["video"])["images"]
        return [round(float(np.asarray(frame).mean()) / 20) for frame in frames]

    for start, length, first in ((0.25, 0.25, 6), (-0.125, 0.125, 9)):
        overrun = Record("time", {"start_time": start, "duration": 1.0})
        assert kept(overrun, False) == list(range(first, 12))
        with pytest.raises(ValueError, match="requested duration"):
            kept(overrun, True)
        exact = Record("time", {"start_time": start, "duration": length})
        assert kept(exact, True) == list(range(first, 12))

    # 5/24 + 7/24 is an exact fit, even though both round up as decimal seconds.
    frames = Record("frames", {"start_frame": 5, "frame_count": 8})
    assert kept(frames, False) == list(range(5, 12))
    with pytest.raises(ValueError, match="requested duration"):
        kept(frames, True)
    assert kept(Record("frames", {"start_frame": 5, "frame_count": 7}), True) == list(range(5, 12))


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
