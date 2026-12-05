"""A frame window yields the same selected pictures in its video and images."""

from fractions import Fraction
from io import BytesIO

import av
import numpy as np
import pytest
from dinkster_api.v1 import (
    Record,
    assemble_video,
    disassemble_video,
    effective_video_facts,
    video_from_source,
)
from dinkster_schema.execution import use_needed_outputs
from dinkster_schema.reporting import use_reporter
from dinkster_video.video_frames import GetVideoFrames


def test_fit_rule_follows_selection_and_trims_the_end() -> None:
    images = np.broadcast_to(
        np.arange(50, dtype=np.uint8)[:, None, None, None] * 4, (50, 20, 28, 3)
    ).copy()
    source = assemble_video(images, fps=10)
    result = GetVideoFrames.execute(video=source, fit_to=Record("Wan", {}))
    assert result["images"].shape == (49, 24, 32, 3)
    np.testing.assert_array_equal(result["images"][:, 0, 0, 0], np.arange(49) * 4)
    selected = GetVideoFrames.execute(
        video=source,
        start_frame=2,
        frame_count=12,
        pick=Record("every-nth", {"nth": 2}),
        fit_to=Record("custom", {"size_multiple": 7, "frame_step": 5, "frame_extra": 3}),
    )
    assert selected["images"].shape == (8, 21, 28, 3)
    np.testing.assert_array_equal(selected["images"][:, 0, 0, 0], np.arange(2, 18, 2) * 4)
    assert selected["frame_count"] == 8
    with pytest.raises(ValueError, match=r"^The video has too few frames for this rule\.$"):
        GetVideoFrames.execute(video=source, frame_count=4, fit_to=Record("MiniMax H3", {}))


def test_get_video_frames_selects_window_and_omits_unused_images() -> None:
    images = np.broadcast_to(
        np.arange(12, dtype=np.float32)[:, None, None, None] / 12, (12, 8, 10, 3)
    ).copy()
    source = assemble_video(images, fps=6)
    for pick, indices, rate in (
        (Record("every-nth", {"nth": 2}), [2, 4, 6, 8, 10], 3.0),
        (Record("evenly-spaced", {"count": 3}), [2, 4, 7], 3.0),
        (Record("evenly-spaced", {"count": 1}), [5], 1.0),
        (Record("random", {"count": 3, "seed": 5}), [4, 6, 7], 3.0),
    ):
        result = GetVideoFrames.execute(video=source, start_frame=2, frame_count=6, pick=pick)
        np.testing.assert_array_equal(result["images"], images[indices])
        np.testing.assert_array_equal(disassemble_video(result["video"])["images"], images[indices])
        assert (result["frame_count"], result["fps"]) == (len(indices), rate)
    result = GetVideoFrames.execute(
        video=source, start_frame=1, frame_count=3, pick=Record("every-nth", {"nth": 2})
    )
    np.testing.assert_array_equal(result["images"], images[[1, 3, 5]])
    result = GetVideoFrames.execute(
        video=source, start_frame=1, frame_count=3, pick=Record("every-nth", {"nth": 2}), fps=3
    )
    np.testing.assert_array_equal(result["images"], images[[2, 6, 10]])
    picture = np.broadcast_to(
        np.arange(10, dtype=np.uint8)[None, None, :, None] * 20, (1, 8, 10, 3)
    ).copy()
    sized_source = assemble_video(picture, fps=6)
    cropped = GetVideoFrames.execute(video=sized_source, width=6, height=8)
    np.testing.assert_array_equal(cropped["images"], picture[:, :, 2:8])
    for width, height in ((20, 0), (0, 16)):
        resized = GetVideoFrames.execute(video=sized_source, width=width, height=height)
        assert resized["images"].shape == (1, 16, 20, 3)
        resized_facts = effective_video_facts(resized["video"])
        assert (resized_facts["width"], resized_facts["height"]) == (20, 16)
    with use_needed_outputs(("video", "fps", "frame_count")):
        result = GetVideoFrames.execute(video=source, start_frame=3, frame_count=5)
    assert set(result) == {"video", "fps", "frame_count"}
    assert (result["fps"], result["frame_count"]) == (6.0, 5)
    assert effective_video_facts(result["video"])["duration"] == Fraction(5, 6)
    encoded = BytesIO()
    with av.open(encoded, "w", format="matroska") as output:
        stream = output.add_stream("ffv1", rate=7)
        stream.width, stream.height, stream.pix_fmt = 14, 8, "bgr0"
        for index in range(17):
            frame = av.VideoFrame.from_ndarray(
                np.full((8, 14, 3), index * 13, dtype=np.uint8), format="rgb24"
            )
            frame.pts, frame.time_base = index, Fraction(1, 7)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    video = video_from_source(encoded.getvalue())
    warnings = []
    with use_reporter(lambda name, data, blob: warnings.append(data) if name == "log" else None):
        decoded = GetVideoFrames.execute(video=video, start_frame=15, frame_count=8)
    assert decoded["frame_count"] == 2
    from dinkster_api.v1 import EditedImage, materialize_media

    assert isinstance(decoded["images"], EditedImage)
    assert decoded["images"].source_kind == "video"
    np.testing.assert_array_equal(
        materialize_media(decoded["images"], normalize=False)[:, 0, 0, 0], [195, 208]
    )
    assert not warnings
    with use_reporter(lambda name, data, blob: warnings.append(data) if name == "log" else None):
        with use_needed_outputs(("video", "fps", "frame_count")):
            metadata = GetVideoFrames.execute(video=video, start_frame=15, frame_count=8)
    assert metadata["frame_count"] == 3
    assert warnings[0]["level"] == "warning"
    assert warnings[0]["code"] == "video.estimated_timing"
    assert "estimated and may be slightly off" in warnings[0]["message"]
