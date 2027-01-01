from __future__ import annotations

import io
from fractions import Fraction
from typing import Any, cast

import av
import numpy as np
import pytest
from dinkster_api.v1 import (
    Record,
    disassemble_video,
    effective_video_facts,
    flip_edit,
    iter_video_pixels,
    rotate_90_edit,
    save_video_stream,
    video_from_source,
)
from dinkster_media.video.video_edits import (
    ChangeVideoRate,
    OrientVideo,
    RepeatVideo,
    ReverseVideo,
    SelectVideoFrames,
)
from dinkster_media.video.video_info import VideoInfo
from dinkster_values import apply_media_edits_eager
from dinkster_video_runtime.runtime import iter_video_audio


def _vfr_audio_clip(
    pts_ms: tuple[int, ...] = (0, 40, 140, 190, 350),
    width: int = 12,
    height: int = 8,
) -> tuple[bytes, np.ndarray]:
    frames = []
    for idx in range(len(pts_ms)):
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        for y in range(height):
            for x in range(width):
                arr[y, x, 0] = (idx * 41 + y * 19 + x * 7) % 256
                arr[y, x, 1] = (idx * 17 + y * 29 + x * 11 + 50) % 256
                arr[y, x, 2] = (idx * 23 + y * 13 + x * 31 + 100) % 256
        frames.append(arr)
    stacked = np.stack(frames)

    sample_rate = 48_000
    total_samples = sample_rate // 2
    samples_i16 = (
        np.sin(2 * np.pi * 440.0 * np.arange(total_samples) / sample_rate) * 16_000
    ).astype(np.int16)

    buf = io.BytesIO()
    with av.open(buf, mode="w", format="matroska") as out:
        vstream = cast(Any, out.add_stream("ffv1", rate=25))
        vstream.width = width
        vstream.height = height
        vstream.pix_fmt = "bgr0"
        vstream.codec_context.time_base = Fraction(1, 1000)
        astream = cast(Any, out.add_stream("flac", rate=sample_rate))
        astream.layout = "mono"

        for t_ms, arr in zip(pts_ms, stacked, strict=True):
            vf = av.VideoFrame.from_ndarray(arr, format="rgb24").reformat(format="bgr0")
            vf.time_base = Fraction(1, 1000)
            vf.pts = t_ms
            for pkt in vstream.encode(vf):
                out.mux(pkt)
        for pkt in vstream.encode():
            out.mux(pkt)

        pos = 0
        while pos < total_samples:
            chunk = samples_i16[pos : pos + 1024]
            af = av.AudioFrame.from_ndarray(chunk[None, :], format="s16", layout="mono")
            af.sample_rate = sample_rate
            af.time_base = Fraction(1, sample_rate)
            af.pts = pos
            for pkt in astream.encode(af):
                out.mux(pkt)
            pos += len(chunk)
        for pkt in astream.encode():
            out.mux(pkt)
    return buf.getvalue(), stacked


def test_orient_video_records_flip_and_quarter_turn_preserving_vfr_and_audio() -> None:
    mkv_bytes, frames_u8 = _vfr_audio_clip()
    base = video_from_source(mkv_bytes)
    base_pts = [t for t, _ in iter_video_pixels(base)]
    base_audio = [(t, f.to_ndarray()) for t, f in iter_video_audio(base)]
    base_audio_cat = np.concatenate([chunk for _, chunk in base_audio], axis=1)

    noop = cast(dict[str, object], OrientVideo.execute(video=base)["video"])
    assert noop["edits"] == []

    oriented = cast(
        dict[str, object],
        OrientVideo.execute(video=base, flip="horizontal", rotate="90")["video"],
    )
    assert oriented["edits"] == [
        {"flip": {"horizontal": True, "vertical": False}},
        {"rotate_90": {"clockwise": 1}},
    ]
    facts = effective_video_facts(oriented)
    assert (facts["width"], facts["height"]) == (8, 12)
    assert facts["duration"] == effective_video_facts(base)["duration"]

    info = VideoInfo.execute(video=oriented)
    assert (info["width"], info["height"]) == (8, 12)
    assert info["has_audio"] is True

    expected = apply_media_edits_eager(
        frames_u8.astype(np.float32) / 255.0,
        [flip_edit(horizontal=True), rotate_90_edit(1)],
    )
    actual_frames = list(iter_video_pixels(oriented))
    assert [t for t, _ in actual_frames] == base_pts
    np.testing.assert_array_equal(np.stack([p for _, p in actual_frames]), expected)

    actual_audio = [(t, f.to_ndarray()) for t, f in iter_video_audio(oriented)]
    assert [t for t, _ in actual_audio] == [t for t, _ in base_audio]
    np.testing.assert_array_equal(
        np.concatenate([chunk for _, chunk in actual_audio], axis=1), base_audio_cat
    )

    saved = io.BytesIO()
    save_video_stream(oriented, saved, container="mkv", codec="ffv1")
    reloaded = video_from_source(saved.getvalue())
    reloaded_frames = list(iter_video_pixels(reloaded))
    assert [t for t, _ in reloaded_frames] == base_pts
    np.testing.assert_array_equal(np.stack([p for _, p in reloaded_frames]), expected)


def test_orient_video_order_roundtrip_and_validation() -> None:
    mkv_bytes, frames_u8 = _vfr_audio_clip(pts_ms=(0, 50, 130))
    base = video_from_source(mkv_bytes)

    # Full 360-degree turn restores the original asymmetric pixels.
    rot_90 = OrientVideo.execute(video=base, rotate="90")["video"]
    rot_360 = OrientVideo.execute(video=rot_90, rotate="270")["video"]
    np.testing.assert_array_equal(
        np.stack([p for _, p in iter_video_pixels(rot_360)]),
        frames_u8.astype(np.float32) / 255.0,
    )

    # Flip then rotate differs from rotate then flip on asymmetric input.
    flip_then_rot = OrientVideo.execute(video=base, flip="vertical", rotate="90")["video"]
    rot_then_flip = OrientVideo.execute(video=rot_90, flip="vertical")["video"]
    assert not np.array_equal(
        np.stack([p for _, p in iter_video_pixels(flip_then_rot)]),
        np.stack([p for _, p in iter_video_pixels(rot_then_flip)]),
    )

    with pytest.raises(ValueError, match="rotate"):
        OrientVideo.execute(video=base, rotate="45")
    with pytest.raises(ValueError, match="flip"):
        OrientVideo.execute(video=base, flip="diagonal")


@pytest.mark.parametrize(
    ("operation", "indices", "times_ms", "duration_ms", "has_audio"),
    [
        ("preserve", [1, 3], [0, 150], 350, True),
        ("pack", [1, 3], [0, 40], 80, False),
        ("reverse", [4, 3, 2, 1, 0], [0, 40, 200, 250, 350], 390, True),
        (
            "whole_clip",
            [0, 1, 2, 3, 4] * 2,
            [0, 40, 140, 190, 350, 390, 430, 530, 580, 740],
            780,
            True,
        ),
        (
            "each_frame",
            [0, 0, 1, 1, 2, 2, 3, 3, 4, 4],
            [0, 40, 80, 180, 280, 330, 380, 540, 700, 740],
            780,
            False,
        ),
        ("resample", [0, 1, 3, 3], [0, 100, 200, 300], 390, True),
        ("reinterpret", [0, 1, 2, 3, 4], [0, 100, 200, 300, 400], 500, False),
    ],
)
def test_temporal_nodes_keep_selected_pixels_times_and_audio_policy(
    operation: str, indices: list[int], times_ms: list[int], duration_ms: int, has_audio: bool
) -> None:
    encoded, pixels = _vfr_audio_clip()
    source = video_from_source(encoded)
    if operation in ("preserve", "pack"):
        result = SelectVideoFrames.execute(
            video=source,
            start=1,
            end=Record("frame", {"stop": 5}),
            step=2,
            timing=Record(operation, {}),
        )["video"]
    elif operation == "reverse":
        result = ReverseVideo.execute(video=source)["video"]
    elif operation in ("whole_clip", "each_frame"):
        result = RepeatVideo.execute(video=source, times=2, order=Record(operation, {}))["video"]
    else:
        result = ChangeVideoRate.execute(
            video=source, numerator=30, denominator=3, mode=Record(operation, {})
        )["video"]
    decoded = list(iter_video_pixels(result))
    assert [time for time, _ in decoded] == [Fraction(ms, 1000) for ms in times_ms]
    np.testing.assert_array_equal(
        np.stack([frame for _, frame in decoded]), pixels[indices].astype(np.float32) / 255.0
    )
    assert disassemble_video(result)["duration"] == duration_ms / 1000
    assert bool(list(iter_video_audio(result))) is has_audio


def test_temporal_nodes_refuse_invalid_bounds_and_rates() -> None:
    encoded, _ = _vfr_audio_clip()
    source = video_from_source(encoded)
    with pytest.raises(ValueError, match="step"):
        SelectVideoFrames.execute(
            video=source, start=0, end=Record("rest", {}), step=0, timing=Record("preserve", {})
        )
    for denominator in (0, -1, True):
        with pytest.raises(ValueError, match="denominator"):
            ChangeVideoRate.execute(
                video=source, numerator=30, denominator=denominator, mode=Record("resample", {})
            )
