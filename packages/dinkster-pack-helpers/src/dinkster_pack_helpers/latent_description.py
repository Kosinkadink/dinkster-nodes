"""JSON-safe descriptions shared by latent producers and file boundaries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, NotRequired, TypedDict


class TemporalPacking(TypedDict):
    """Cell sizes in picture frames for video or waveform samples for audio."""

    axis: int
    first: int
    stride: int


class LatentDescription(TypedDict):
    kind: Literal["picture", "video", "audio", "volume", "layers"]
    temporal: NotRequired[TemporalPacking]
    frame_rate: NotRequired[float]
    sample_rate: NotRequired[int]


_METADATA_FIELDS = (
    "description",
    "stream_metadata",
    "type",
    "downscale_ratio_spacial",
    "downscale_ratio_temporal",
    "picture_frames",
    "frame_count_latent",
    "sample_rate",
    "batch_index",
)


def latent_metadata(latent: Mapping[str, Any]) -> dict[str, Any]:
    return {key: latent[key] for key in _METADATA_FIELDS if key in latent}
