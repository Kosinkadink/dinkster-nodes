"""A frame window yields the same selected pictures in its video and images."""

from pathlib import Path

import numpy as np
import pytest
from dinkster_api.v1 import (
    Record,
    SlotValue,
    assemble_video,
    disassemble_video,
    image_input,
)
from dinkster_media.image.crop import Crop
from dinkster_media.video.video_edits import TrimVideo
from dinkster_media.video.video_frames import GetVideoFrames
from dinkster_media.video.video_load_preview import LoadVideoPreview
from dinkster_schema.automatic import work_out_automatic


def test_load_video_samples_the_cut_and_preserves_the_cropped_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DINKSTER_PACK_SCRATCH", str(tmp_path))
    schema = LoadVideoPreview.define_schema()
    choices = {
        "trim": "on",
        "trim.unit": "frames",
        "crop": "on",
        "crop.set_by": "edges",
        "frames": "on",
        "frames.pick": "every-nth",
        "frames.fit_to": "nothing",
        "frames.load_as": "images",
    }
    auto = work_out_automatic(
        schema.body,
        {
            "file": {"digest": "clip"},
            "trim.unit.start_frame": 22500,
            "trim.unit.frame_count": 300,
            "frames.pick.nth": 3,
        },
        {},
        choices,
        derived=schema.derived,
        file_facts={"clip": {"width": 1920, "height": 1080, "frames": 45000, "fps": 30.0}},
    )
    assert auto["frames.frame_count"].value == 100
    assert auto["frames.fps"].value == 0
    assert auto["frames.width"].value == auto["frames.height"].value == 0

    pixels = np.arange(12 * 8 * 10 * 3).reshape(12, 8, 10, 3).astype(np.uint8)
    waveform = np.arange(16000, dtype=np.float32).reshape(1, 1, -1) / 16000
    source = assemble_video(pixels, fps=6, audio={"waveform": waveform, "sample_rate": 8000})
    unit = Record("frames", {"start_frame": 2, "frame_count": 6})
    edges = Record("edges", {"left": 3, "bottom": 2})
    pick = Record("every-nth", {"nth": 3})
    trimmed = TrimVideo.execute(video=source, unit=unit)["video"]
    cropped = Crop.execute(input=SlotValue("video", trimmed), set_by=edges)["result_kind"]["result"]
    expected = GetVideoFrames.execute(video=cropped, pick=pick)
    result = LoadVideoPreview.execute(
        file=source,
        trim=Record("on", {"unit": unit}),
        crop=Record("on", {"set_by": edges}),
        frames=Record("on", {"pick": pick}),
    )
    frames = result["frames"]
    assert (frames["frame_count"], frames["fps"]) == (2, 2)
    np.testing.assert_array_equal(image_input(frames["images"]), image_input(expected["images"]))
    np.testing.assert_array_equal(frames["audio"]["waveform"], expected["audio"]["waveform"])
    assert frames["audio"]["waveform"].shape[-1] == 8000
    assert frames["images"].shape == (2, 6, 6, 3)
    np.testing.assert_array_equal(
        image_input(disassemble_video(result["video"])["images"]), image_input(expected["images"])
    )
