"""Tracked reinsertion behavior for image batches and VIDEO values."""

from __future__ import annotations

import io
from fractions import Fraction
from typing import Any, cast

import av
import dinkster_image.support as image_support
import numpy as np
import pytest
from dinkster_api.v1 import Region, assemble_video, video_from_source
from dinkster_image._draft_initialization import TrackedUncrop


def _frames(count: int = 3, height: int = 6, width: int = 8, channels: int = 3) -> np.ndarray:
    values = np.arange(count * height * width * channels, dtype=np.float32)
    return values.reshape(count, height, width, channels) / max(1, values.size - 1)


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


def test_uncrop_resizes_processed_crops_and_applies_soft_masks_and_opacity() -> None:
    base = np.zeros((2, 6, 8, 3), dtype=np.float32)
    crop = np.ones((2, 2, 2, 3), dtype=np.float32)
    masks = np.stack((np.full((2, 2), 0.5, np.float32), np.ones((2, 2), np.float32)))
    regions = [Region(1, 1, 4, 3), Region(6, 4, 4, 4)]

    result = cast(
        "np.ndarray",
        TrackedUncrop.execute(
            base=base,
            crop=crop,
            regions=regions,
            masks=masks,
            opacity=0.5,
            interpolation="nearest-exact",
        )["media"],
    )

    assert np.all(result[0, 1:4, 1:5] == 0.25)
    assert np.all(result[1, 4:6, 6:8] == 0.5)
    assert not result[0, :1].any() and not result[0, :, 5:].any()
    assert not result[1, :4].any() and not result[1, :, :6].any()


@pytest.mark.parametrize(
    ("limit_name", "limit", "match"),
    [
        ("MAX_IMAGE_BYTES", 383, "output exceeds"),
        ("MAX_DIMENSION", 3, "output dimensions exceed"),
    ],
)
def test_uncrop_checks_base_allocation_limits_with_zero_regions(
    monkeypatch: pytest.MonkeyPatch,
    limit_name: str,
    limit: int,
    match: str,
) -> None:
    base = np.zeros((2, 4, 4, 3), dtype=np.float32)
    crop = np.zeros((2, 1, 1, 3), dtype=np.float32)
    monkeypatch.setattr(image_support, limit_name, limit)

    with pytest.raises(ValueError, match=match):
        TrackedUncrop.execute(
            base=base,
            crop=crop,
            regions=[Region(0, 0, 0, 0)] * 2,
        )


@pytest.mark.parametrize(
    ("crop_count", "region_count", "mask_count", "match"),
    [(1, 2, 2, "crop frame count"), (2, 1, 2, "region count"), (2, 2, 1, "mask count")],
)
def test_uncrop_rejects_every_temporal_mismatch(
    crop_count: int, region_count: int, mask_count: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        TrackedUncrop.execute(
            base=_frames(2),
            crop=_frames(crop_count, 2, 2),
            regions=[Region(0, 0, 2, 2)] * region_count,
            masks=np.ones((mask_count, 2, 2), np.float32),
        )


def test_video_uncrop_accepts_image_crop_and_rejects_video_rate_mismatch() -> None:
    base = _video(_frames(2), fps=Fraction(24))
    regions = [Region(0, 0, 2, 2)] * 2
    image_crop = np.ones((2, 2, 2, 3), dtype=np.float32)
    result = TrackedUncrop.execute(base=base, crop=image_crop, regions=regions)
    assert cast("dict[str, Any]", result["media"])["components"]["fps"] == 24

    with pytest.raises(ValueError, match="timeline rates"):
        TrackedUncrop.execute(
            base=base,
            crop=_video(image_crop, fps=Fraction(25)),
            regions=regions,
        )


def test_untagged_encoded_video_is_rejected_without_inventing_color_metadata() -> None:
    encoded = io.BytesIO()
    with av.open(encoded, mode="w", format="mp4") as container:
        stream = container.add_stream("libx264", rate=24)
        stream.width = stream.height = 8
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((8, 8, 3), np.uint8), format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    video = video_from_source(encoded.getvalue())
    probe = cast("dict[str, object]", video["probe"])
    assert probe["color_space"] == "unknown"
    original_probe = probe.copy()

    with pytest.raises(ValueError, match="metadata cannot be represented"):
        TrackedUncrop.execute(base=video, crop=_frames(1), regions=[Region(0, 0, 0, 0)])
    assert video["probe"] == original_probe
