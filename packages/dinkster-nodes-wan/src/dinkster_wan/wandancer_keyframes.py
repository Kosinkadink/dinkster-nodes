from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    TypeExpr,
    initialize_inference_process,
    materialize_audio,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import AUDIO as _AUDIO
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MASK as _MASK


def _pad_keyframes(
    images: Any, segment_length: int, segment_index: int, audio: Mapping[str, Any]
) -> tuple[Any, Any, dict[str, Any]]:
    torch = importlib.import_module("torch")
    shape: tuple[int, int, int, int] = images.shape
    count, height, width, channels = shape
    audio_duration = audio["waveform"].shape[-1] / audio["sample_rate"]
    segment_duration = segment_length / 30
    num_segments = int((audio_duration - 0.2) / segment_duration) + 1 if audio_duration > 0.2 else 0
    total_frames = num_segments * segment_length
    mask = torch.zeros((segment_length, height, width), device=images.device, dtype=images.dtype)
    keyframes = torch.zeros(
        (segment_length, height, width, channels), device=images.device, dtype=images.dtype
    )
    if total_frames > 0 and count > 0:
        frame_interval = float(total_frames) / count
        segment_count = int(math.ceil(total_frames / segment_length))
        images_before = 0
        for previous in range(segment_index):
            end = (
                total_frames - segment_length * previous - 1
                if previous == segment_count - 1
                else segment_length - 1
            )
            consumed = 0
            while consumed * frame_interval < end - frame_interval:
                consumed += 1
            images_before += consumed
        end = (
            total_frames - segment_length * segment_index - 1
            if segment_index == segment_count - 1
            else segment_length - 1
        )
        positions: list[tuple[int, int]] = []
        index = 0
        while index * frame_interval < end - frame_interval:
            positions.append((int(math.ceil(frame_interval * index)), images_before + index))
            index += 1
        positions.append((end, images_before + index))
        valid_positions = [
            (position, index)
            for position, index in positions
            if index < count and position < segment_length
        ]
        if valid_positions:
            frame_positions, image_indices = zip(*valid_positions, strict=True)
            frame_positions = torch.tensor(frame_positions, dtype=torch.long, device=images.device)
            image_indices = torch.tensor(image_indices, dtype=torch.long, device=images.device)
            mask[frame_positions] = 1
            keyframes[frame_positions] = images[image_indices]
    start_time = segment_index * segment_duration
    end_time = min(start_time + segment_duration, audio_duration)
    rate = audio["sample_rate"]
    segment = {
        "waveform": audio["waveform"][:, :, int(start_time * rate) : int(end_time * rate)],
        "sample_rate": rate,
    }
    return keyframes, mask, segment


class WanDancerPadKeyframes(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.wan_dancer_pad_keyframes",
            category="image/video",
            body=(
                Input("images", _IMAGE),
                Input(
                    "segment_length",
                    _INT,
                    default=149,
                    widget=NumberWidget(min=1, max=10000),
                    tooltip="Length of this segment (usually 149 frames)",
                ),
                Input(
                    "segment_index",
                    _INT,
                    default=0,
                    widget=NumberWidget(min=0, max=100),
                    tooltip="Which segment this is (0 for first, 1 for second, etc.)",
                ),
                Input(
                    "audio",
                    _AUDIO,
                    tooltip="Audio to calculate total output frames from and extract segment "
                    "audio.",
                ),
                Output("keyframes_sequence", _IMAGE, tooltip="Padded keyframe sequence"),
                Output("keyframes_mask", _MASK, tooltip="Mask indicating valid frames"),
                Output("audio_segment", _AUDIO, tooltip="Audio segment for this video segment"),
            ),
            display_name="WanDancer Pad Keyframes",
        )
        return with_identity_replacement(schema, "WanDancerPadKeyframes")

    @classmethod
    def execute(
        cls, *, images: object, segment_length: int, segment_index: int, audio: object
    ) -> Mapping[str, object]:
        initialize_inference_process()
        frames, mask, segment = _pad_keyframes(
            materialize_image(images), segment_length, segment_index, materialize_audio(audio)
        )
        return cls.outputs(keyframes_sequence=frames, keyframes_mask=mask, audio_segment=segment)


class WanDancerPadKeyframesList(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.wan_dancer_pad_keyframes_list",
            category="image/video",
            body=(
                Input("images", _IMAGE),
                Input(
                    "segment_length",
                    _INT,
                    default=149,
                    widget=NumberWidget(min=1, max=10000),
                    tooltip="Length of each segment (usually 149 frames)",
                ),
                Input(
                    "num_segments",
                    _INT,
                    default=1,
                    widget=NumberWidget(min=1, max=100),
                    tooltip="How many padded segments to emit as lists.",
                ),
                Input("audio", _AUDIO, tooltip="Audio to slice for each emitted segment."),
                Output(
                    "keyframes_sequence",
                    TypeExpr.list_of(_IMAGE),
                    tooltip="Padded keyframe sequences",
                ),
                Output(
                    "keyframes_mask",
                    TypeExpr.list_of(_MASK),
                    tooltip="Masks indicating valid frames",
                ),
                Output(
                    "audio_segment",
                    TypeExpr.list_of(_AUDIO),
                    tooltip="Audio segment for each video segment",
                ),
            ),
            display_name="WanDancer Pad Keyframes List",
        )
        return with_identity_replacement(schema, "WanDancerPadKeyframesList")

    @classmethod
    def execute(
        cls, *, images: object, segment_length: int, num_segments: int, audio: object
    ) -> Mapping[str, object]:
        initialize_inference_process()
        pixels, sound = materialize_image(images), materialize_audio(audio)
        frames, masks, segments = zip(
            *(
                _pad_keyframes(pixels, segment_length, index, sound)
                for index in range(num_segments)
            ),
            strict=True,
        )
        return cls.outputs(
            keyframes_sequence=list(frames),
            keyframes_mask=list(masks),
            audio_segment=list(segments),
        )
