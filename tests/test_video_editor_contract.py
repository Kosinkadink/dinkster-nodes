"""Video edit documents persist raw values while the runtime uses aligned values."""

from __future__ import annotations

import io
from collections.abc import Mapping
from fractions import Fraction
from typing import Any, cast

import av
import numpy as np
import pytest
from dinkster_api.v1 import edit_video
from dinkster_values import (
    decode_video,
    encode_video,
    validate_video_encoded,
    video_from_source,
    video_meta,
)
from dinkster_video_runtime import disassemble_video


def _source(*, width: int = 64, height: int = 32, frame_count: int = 20) -> bytes:
    output = io.BytesIO()
    with av.open(output, "w", format="mp4") as opened:
        mux = cast(Any, opened)
        stream = mux.add_stream("libx264", rate=10)
        stream.width, stream.height = width, height
        stream.pix_fmt = "yuv420p"
        stream.codec_context.thread_count = 1
        stream.codec_context.max_b_frames = 0
        stream.gop_size = 5
        stream.options = {"crf": "0", "x264-params": "scenecut=0"}
        for index in range(frame_count):
            pixels = np.empty((height, width, 3), np.uint8)
            pixels[..., 0] = index * 10
            pixels[..., 1] = np.arange(width, dtype=np.uint8)
            pixels[..., 2] = np.arange(height, dtype=np.uint8)[:, None]
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, 10)
            for packet in stream.encode(frame):
                mux.mux(packet)
        for packet in stream.encode():
            mux.mux(packet)
    return output.getvalue()


def test_raw_crop_persists_while_runtime_uses_even_aligned_values() -> None:
    raw_crop = {"x": 13, "y": 5, "width": 201, "height": 101}
    source = video_from_source(_source(width=256, height=128, frame_count=3))
    raw = edit_video(source, {"crop": raw_crop})
    normalized = edit_video(source, {"crop": {"x": 12, "y": 4, "width": 200, "height": 100}})

    assert decode_video(encode_video(raw))["edits"] == [{"crop": raw_crop}]
    assert cast(Mapping[str, object], video_meta(raw)["effective"])["width"] == 200
    assert cast(Mapping[str, object], video_meta(raw)["effective"])["height"] == 100
    np.testing.assert_array_equal(
        disassemble_video(raw)["images"], disassemble_video(normalized)["images"]
    )


def test_video_validation_accepts_remote_qualified_ram_cost() -> None:
    value = video_from_source(_source())
    encoded = encode_video(value)
    metadata = dict(video_meta(value))
    cost = cast(Mapping[str, int], metadata["cost"])["ram"]
    metadata["cost"] = {"ram@remote-video": cost}
    validate_video_encoded(encoded, metadata)
    # The receiver charges what it holds, so only the cost's shape is checked.
    metadata["cost"] = {"ram@remote-video": cost + 1}
    validate_video_encoded(encoded, metadata)
    metadata["cost"] = {"vram@remote-video": cost}
    with pytest.raises(ValueError, match="one RAM residency"):
        validate_video_encoded(encoded, metadata)
