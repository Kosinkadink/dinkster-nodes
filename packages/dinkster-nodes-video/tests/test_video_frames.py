"""A frame window yields the same selected pictures in its video and images."""

from fractions import Fraction

import numpy as np
from dinkster_api.v1 import Record, assemble_video, disassemble_video, effective_video_facts
from dinkster_schema.execution import use_needed_outputs
from dinkster_video.video_frames import GetVideoFrames


def test_get_video_frames_selects_window_and_omits_unused_images() -> None:
    images = np.broadcast_to(
        np.arange(12, dtype=np.float32)[:, None, None, None] / 12, (12, 8, 10, 3)
    ).copy()
    source = assemble_video(images, fps=6)
    for pick, indices, rate in (
        (Record("every-nth", {"nth": 2}), [2, 4, 6], 3.0),
        (Record("evenly-spaced", {"count": 3}), [2, 4, 7], 3.0),
        (Record("evenly-spaced", {"count": 1}), [5], 1.0),
        (Record("random", {"count": 3, "seed": 5}), [4, 6, 7], 3.0),
    ):
        result = GetVideoFrames.execute(video=source, start_frame=2, frame_count=6, pick=pick)
        np.testing.assert_array_equal(result["images"], images[indices])
        np.testing.assert_array_equal(disassemble_video(result["video"])["images"], images[indices])
        assert (result["frame_count"], result["fps"]) == (len(indices), rate)
    with use_needed_outputs(("video", "fps", "frame_count")):
        result = GetVideoFrames.execute(video=source, start_frame=3, frame_count=5)
    assert set(result) == {"video", "fps", "frame_count"}
    assert (result["fps"], result["frame_count"]) == (6.0, 5)
    assert effective_video_facts(result["video"])["duration"] == Fraction(5, 6)
