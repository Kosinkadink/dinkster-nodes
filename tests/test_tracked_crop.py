"""Tracked crop and reinsertion behavior for image batches and VIDEO values."""

from __future__ import annotations

import io
from fractions import Fraction
from typing import Any, cast

import numpy as np
import pytest
from dinkster_api.v1 import (
    Detection,
    Region,
    assemble_video,
    bind_video_value,
    disassemble_video,
    edit_video,
    save_video_stream,
    video_from_source,
)
from dinkster_image._draft_initialization import (
    TrackedCrop,
)


def _frames(count: int = 3, height: int = 6, width: int = 8, channels: int = 3) -> np.ndarray:
    values = np.arange(count * height * width * channels, dtype=np.float32)
    return values.reshape(count, height, width, channels) / max(1, values.size - 1)


def _audio() -> dict[str, object]:
    waveform = np.linspace(-1, 1, 4_800, dtype=np.float32)[None, None]
    return {"waveform": waveform, "sample_rate": 16_000}


def _video(
    frames: np.ndarray,
    *,
    fps: Fraction = Fraction(30_000, 1_001),
    audio: object = None,
) -> dict[str, object]:
    return assemble_video(
        frames,
        fps=fps,
        audio=audio,
        bit_depth="10",
        color_space="HDR PQ",
    )


def _video_frames(value: object) -> np.ndarray:
    video = cast("dict[str, Any]", value)
    return cast("np.ndarray", video["components"]["images"])


def test_mask_tracking_uses_largest_window_and_preserves_soft_masks() -> None:
    frames = _frames()
    masks = np.zeros((3, 6, 8), dtype=np.float32)
    masks[0, 1:3, 1:3] = 0.25
    masks[1, 2:6, 5:8] = np.linspace(0.1, 0.9, 12, dtype=np.float32).reshape(4, 3)

    result = TrackedCrop.execute(media=frames, source="masks", masks=masks, threshold=0.2)
    cropped = cast("np.ndarray", result["media"])
    cropped_masks = cast("np.ndarray", result["masks"])
    regions = cast("list[Region]", result["regions"])

    assert cropped.shape == (3, 4, 3, 3)
    assert regions == [Region(0, 0, 3, 4), Region(5, 2, 3, 4), Region(0, 0, 0, 0)]
    np.testing.assert_array_equal(cropped[0], frames[0, 0:4, 0:3])
    np.testing.assert_array_equal(cropped[1], frames[1, 2:6, 5:8])
    np.testing.assert_array_equal(cropped_masks[1], masks[1, 2:6, 5:8])
    assert not cropped[2].any()
    assert not cropped_masks[2].any()


def test_boxes_clip_fractional_negative_and_border_regions_before_centering() -> None:
    frames = _frames()
    detection_mask = np.zeros((6, 8), dtype=np.float32)
    detection_mask[:, 6:] = 0.4
    boxes = [
        Region(-2.2, -1.1, 5.4, 3.2),
        Detection("subject", 0.9, Region(5.5, 1.2, 8.0, 4.1), detection_mask),
        Region(20, 20, 0, 4),
    ]

    result = TrackedCrop.execute(
        media=frames,
        source="bounding_boxes",
        bounding_boxes=boxes,
        padding=1,
    )
    cropped = cast("np.ndarray", result["media"])
    masks = cast("np.ndarray", result["masks"])
    regions = cast("list[Region]", result["regions"])

    assert cropped.shape == (3, 6, 5, 3)
    assert regions == [Region(0, 0, 5, 6), Region(3, 0, 5, 6), Region(0, 0, 0, 0)]
    assert np.all(masks[0] == 1)
    np.testing.assert_array_equal(masks[1], detection_mask[:, 3:8])
    assert not masks[2].any()


def test_zero_and_wholly_offscreen_boxes_stay_empty_even_with_padding() -> None:
    result = TrackedCrop.execute(
        media=_frames(3),
        source="bounding_boxes",
        bounding_boxes=[
            Region(2, 2, 0, 2),
            Region(-3, 1, 2, 2),
            Region(8, 1, 2, 2),
        ],
        padding=4,
    )
    assert result["regions"] == [Region(0, 0, 0, 0)] * 3
    assert not cast("np.ndarray", result["media"]).any()
    assert not cast("np.ndarray", result["masks"]).any()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"source": "masks", "masks": np.zeros((1, 6, 8), np.float32)}, "mask count"),
        ({"source": "bounding_boxes", "bounding_boxes": [Region(0, 0, 1, 1)]}, "box count"),
    ],
)
def test_crop_rejects_temporal_mismatch_without_broadcasting(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        cast("Any", TrackedCrop.execute)(media=_frames(), **kwargs)


def test_encoded_edited_video_materializes_without_encoding_and_preserves_metadata(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("DINKSTER_ASSET_VAULT", str(tmp_path))
    frames = _frames(4, 8, 8)
    audio = _audio()
    encoded = io.BytesIO()
    save_video_stream(assemble_video(frames, fps=Fraction(24), audio=audio), encoded)
    source = video_from_source(encoded.getvalue())
    edited = edit_video(source, {"trim": {"start_time": 0, "duration": Fraction(1, 8)}})
    edited = bind_video_value(edited, for_audio_extraction=True)
    expected = disassemble_video(edited)
    count = cast(int, expected["frame_count"])
    masks = np.ones((count, 8, 8), dtype=np.float32)

    result = TrackedCrop.execute(media=edited, masks=masks)
    output = cast("dict[str, Any]", result["media"])
    assert "components" in output and "source" not in output
    assert output["edits"] == []
    output_components = cast("dict[str, object]", output["components"])
    source_probe = cast("dict[str, object]", source["probe"])
    assert output_components["fps"] == source_probe["fps"]
    assert output_components["bit_depth"] == source_probe["bit_depth"]
    assert output_components["color_space"] == source_probe["color_space"]
    assert output_components["color"] == {
        key: source_probe[key] for key in ("primaries", "transfer", "matrix", "range")
    }
    assert output_components["audio"] is not None
    np.testing.assert_array_equal(_video_frames(output), expected["images"])
