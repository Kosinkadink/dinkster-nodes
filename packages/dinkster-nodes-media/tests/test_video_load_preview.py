"""A frame window yields the same selected pictures in its video and images."""

from pathlib import Path

import numpy as np
import pytest
from dinkster_api.v1 import (
    Record,
    assemble_video,
    disassemble_video,
    image_input,
)
from dinkster_media.video.video_edits import TrimVideo
from dinkster_media.video.video_frames import GetVideoFrames
from dinkster_media.video.video_load_preview import LoadVideoPreview
from dinkster_schema.automatic import work_out_automatic
from dinkster_schema.execution import use_needed_outputs


def test_whole_clip_preserves_source_and_strict_cuts_still_fail() -> None:
    source = assemble_video(np.zeros((12, 8, 10, 3), dtype=np.uint8), fps=6)
    with use_needed_outputs(("video",)):
        for unit in (
            Record("time", {}),
            Record("time", {"duration": 2}),
            Record("frames", {"frame_count": 12}),
        ):
            assert LoadVideoPreview.execute(file=source, unit=unit)["video"] == source
        with pytest.raises(ValueError):
            LoadVideoPreview.execute(
                file=source, unit=Record("frames", {"frame_count": 13}), strict_duration=True
            )


def test_load_video_samples_the_cut_and_preserves_the_source_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_PACK_SCRATCH", str(tmp_path))
    schema = LoadVideoPreview.define_schema()
    choices = {
        "unit": "frames",
        "frames": "on",
        "frames.pick": "every-nth",
        "frames.fit_to": "nothing",
        "frames.load_as": "images",
    }
    auto = work_out_automatic(
        schema.body,
        {
            "file": {"digest": "clip"},
            "unit.start_frame": 22500,
            "unit.frame_count": 300,
            "frames.pick.nth": 3,
        },
        {},
        choices,
        derived=schema.derived,
        file_facts={"clip": {"width": 1920, "height": 1080, "frames": 45000, "fps": 30.0}},
    )
    assert "frames.frame_count" not in auto and "frames.start_frame" not in auto
    assert auto["frames.fps"].value == 0
    assert (auto["frames.width"].value, auto["frames.height"].value) == (1920, 1080)

    pixels = np.arange(12 * 8 * 10 * 3).reshape(12, 8, 10, 3).astype(np.uint8)
    waveform = np.arange(16000, dtype=np.float32).reshape(1, 1, -1) / 16000
    source = assemble_video(pixels, fps=6, audio={"waveform": waveform, "sample_rate": 8000})
    unit = Record("frames", {"start_frame": 2, "frame_count": 6})
    pick = Record("every-nth", {"nth": 3})
    trimmed = TrimVideo.execute(video=source, unit=unit)["video"]
    expected = GetVideoFrames.execute(video=trimmed, pick=pick)
    result = LoadVideoPreview.execute(
        file=source,
        unit=unit,
        frames=Record("on", {"pick": pick}),
    )
    frames = result["frames"]
    assert (frames["frame_count"], frames["fps"]) == (2, 2)
    np.testing.assert_array_equal(image_input(frames["images"]), image_input(expected["images"]))
    np.testing.assert_array_equal(frames["audio"]["waveform"], expected["audio"]["waveform"])
    assert frames["audio"]["waveform"].shape[-1] == 8000
    assert frames["images"].shape == (2, 8, 10, 3)
    np.testing.assert_array_equal(
        image_input(disassemble_video(result["video"])["images"]), image_input(expected["images"])
    )


@pytest.mark.parametrize(
    ("pick", "count", "indices"),
    [
        (Record("every-frame", {}), 3, [12, 14, 16]),
        (Record("every-nth", {"nth": 2}), 3, [12, 16, 20]),
        (Record("evenly-spaced", {"count": 3}), 6, [12, 16, 22]),
        (Record("random", {"count": 3, "seed": 5}), 6, [16, 20, 22]),
    ],
)
def test_imported_window_counts_converted_frames_after_source_trim(
    pick: Record, count: int, indices: list[int]
) -> None:
    pixels = np.broadcast_to(np.arange(48, dtype=np.uint8)[:, None, None, None] * 5, (48, 8, 8, 3))
    source = assemble_video(pixels.copy(), fps=8)
    unit = Record("frames", {"start_frame": 8, "frame_count": 32})
    window = Record(
        "window",
        {"fps": 4.0, "start_frame": 2, "frame_count": count, "pick": pick},
    )
    with use_needed_outputs(("frames.images",)):
        result = LoadVideoPreview.execute(file=source, unit=unit, frames=window)
    assert set(result["frames"]) == {"images"}
    samples = image_input(result["frames"]["images"])[:, 0, 0, 0]
    np.testing.assert_array_equal(np.round(samples * 255 / 5), indices)


def test_output_limit_survives_stride_changes_without_shortening_trim() -> None:
    source = assemble_video(np.zeros((960, 8, 8, 3), dtype=np.uint8), fps=30)
    unit = Record("frames", {"start_frame": 300, "frame_count": 600})
    for nth, limit, expected in ((3, 0, 200), (3, 100, 100), (2, 100, 100), (2, 0, 300)):
        frames = Record(
            "on", {"pick": Record("every-nth", {"nth": nth}), "max_output_frames": limit}
        )
        with use_needed_outputs(("frames.frame_count",)):
            result = LoadVideoPreview.execute(file=source, unit=unit, frames=frames)
        assert result["frames"]["frame_count"] == expected
