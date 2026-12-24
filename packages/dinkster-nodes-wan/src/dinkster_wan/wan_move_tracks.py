from __future__ import annotations

import importlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

from dinkster_api.v1 import (
    BooleanWidget,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Point,
    Points,
    ReplacementCase,
    ReplacementRule,
    StringWidget,
    coerce_points,
    initialize_inference_process,
    materialize_image,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import MASK as _MASK
from dinkster_pack_helpers.declaration_types import POINTS as _POINTS
from dinkster_pack_helpers.declaration_types import STRING as _STRING

_CATEGORY = "model/conditioning/wan/move"


_INTERPOLATIONS = ("linear", "ease_in", "ease_out", "ease_in_out", "constant")


def _points_replacement(schema: NodeSchema, source: str) -> NodeSchema:
    return replace(
        schema,
        display_name=schema.display_name or source,
        search_terms=(*schema.search_terms, source),
        replacements=(
            ReplacementRule(
                from_type=source,
                cases=(
                    ReplacementCase.build(
                        schema.node_type,
                        inputs={spec.id: MappingSource.copy(spec.id) for spec in schema.inputs},
                        outputs={
                            spec.id: "TRACKS" if spec.id == "points" else spec.id
                            for spec in schema.outputs
                        },
                    ),
                ),
            ),
        ),
    )


def parse_json_tracks(tracks: str | Sequence[str]) -> list[Any]:
    tracks_data: list[Any] = []
    try:
        if isinstance(tracks, str):
            tracks_data.extend(json.loads(tracks.replace("'", '"')))
        else:
            for track in tracks:
                tracks_data.append(json.loads(track.replace("'", '"')))
        if tracks_data and isinstance(tracks_data[0], dict) and "x" in tracks_data[0]:
            tracks_data = [tracks_data]
    except json.JSONDecodeError:
        tracks_data = []
    return tracks_data


def _runtime() -> tuple[Any, Any]:
    initialize_inference_process()
    return (
        importlib.import_module("torch"),
        importlib.import_module("dinkster_inference.model_management"),
    )


def _visibility(track_mask: object, length: int, count: int, torch: Any, device: Any) -> Any:
    if track_mask is None:
        return torch.ones((length, count), dtype=torch.bool, device=device)
    mask = materialize_image(track_mask)
    return (mask > 0).any(dim=(1, 2)).unsqueeze(-1)


def points_tensors(
    points: object, *, width: int, height: int, length: int, torch: Any
) -> tuple[Any, Any]:
    value = coerce_points(points).scaled(width, height)
    count = max(len(frame) for frame in value.frames)
    path = torch.zeros((length, count, 2), dtype=torch.float32)
    visible = torch.zeros((length, count), dtype=torch.bool)
    for index in range(length):
        if len(value.frames) != 1 and index >= len(value.frames):
            break
        frame = value.frames[0 if len(value.frames) == 1 else index]
        for track, point in enumerate(frame):
            path[index, track] = torch.tensor((point.x, point.y))
            visible[index, track] = point.visible
    return path, visible


class WanMoveTracksFromCoords(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.wan_move_tracks_from_coords",
            category=_CATEGORY,
            body=(
                Input(
                    "track_coords",
                    _STRING,
                    required=False,
                    default="[]",
                    pin_first=True,
                    widget=StringWidget(multiline=False),
                ),
                Input("track_mask", _MASK, required=False),
                Input("width", _INT, default=832, widget=NumberWidget(min=1)),
                Input("height", _INT, default=480, widget=NumberWidget(min=1)),
                Output("points", _POINTS, preview=True),
                Output("track_length", _INT),
            ),
            display_name="WanMove Tracks from Coordinates",
        )
        return _points_replacement(schema, "WanMoveTracksFromCoords")

    @classmethod
    def execute(
        cls,
        *,
        track_coords: str | Sequence[str] = "[]",
        track_mask: object = None,
        width: int = 832,
        height: int = 480,
    ) -> Mapping[str, object]:
        torch, management = _runtime()
        tracks_data = parse_json_tracks(track_coords)
        track_length = len(tracks_data[0]) if tracks_data else 1
        if any(len(track) != track_length for track in tracks_data):
            raise ValueError("tracks must have the same number of frames")
        track_list = [
            [[track[frame]["x"], track[frame]["y"]] for track in tracks_data]
            for frame in range(track_length)
        ]
        tracks = torch.tensor(
            track_list, dtype=torch.float32, device=management.intermediate_device()
        )
        visible = _visibility(track_mask, track_length, len(tracks_data), torch, tracks.device)
        return cls.outputs(
            points=Points(
                width,
                height,
                tuple(
                    tuple(
                        Point(
                            float(x),
                            float(y),
                            bool(visible[frame, 0 if track_mask is not None else index]),
                        )
                        for index, (x, y) in enumerate(frame_tracks)
                    )
                    for frame, frame_tracks in enumerate(track_list)
                ),
            ),
            track_length=track_length,
        )


class GenerateTracks(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.generate_tracks",
            display_name="Generate Video Tracks",
            category=_CATEGORY,
            search_terms=("motion paths", "camera movement", "trajectory"),
            body=(
                Input("width", _INT, default=832, widget=NumberWidget(min=16, max=4096, step=16)),
                Input("height", _INT, default=480, widget=NumberWidget(min=16, max=4096, step=16)),
                Input(
                    "start_x",
                    _FLOAT,
                    default=0.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip="Normalized X coordinate (0-1) for start position.",
                ),
                Input(
                    "start_y",
                    _FLOAT,
                    default=0.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip="Normalized Y coordinate (0-1) for start position.",
                ),
                Input(
                    "end_x",
                    _FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip="Normalized X coordinate (0-1) for end position.",
                ),
                Input(
                    "end_y",
                    _FLOAT,
                    default=1.0,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip="Normalized Y coordinate (0-1) for end position.",
                ),
                Input("num_frames", _INT, default=81, widget=NumberWidget(min=1, max=1024)),
                Input("num_tracks", _INT, default=5, widget=NumberWidget(min=1, max=100)),
                Input(
                    "track_spread",
                    _FLOAT,
                    default=0.025,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.001),
                    tooltip=(
                        "Normalized distance between tracks. Tracks are spread perpendicular "
                        "to the motion direction."
                    ),
                ),
                Input(
                    "bezier",
                    _BOOLEAN,
                    default=False,
                    tooltip="Enable Bezier curve path using the mid point as control point.",
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Input(
                    "mid_x",
                    _FLOAT,
                    default=0.5,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip=(
                        "Normalized X control point for Bezier curve. Only used when 'bezier' is "
                        "enabled."
                    ),
                ),
                Input(
                    "mid_y",
                    _FLOAT,
                    default=0.5,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip=(
                        "Normalized Y control point for Bezier curve. Only used when 'bezier' is "
                        "enabled."
                    ),
                ),
                Input(
                    "interpolation",
                    _COMBO,
                    widget=ComboWidget(_INTERPOLATIONS),
                    tooltip="Controls the timing/speed of movement along the path.",
                ),
                Input(
                    "track_mask",
                    _MASK,
                    required=False,
                    tooltip="Optional mask to indicate visible frames.",
                ),
                Output("points", _POINTS, preview=True),
                Output("track_length", _INT),
            ),
        )
        return _points_replacement(schema, "GenerateTracks")

    @classmethod
    def execute(
        cls,
        *,
        width: int,
        height: int,
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        num_frames: int,
        num_tracks: int,
        track_spread: float,
        bezier: bool = False,
        mid_x: float = 0.5,
        mid_y: float = 0.5,
        interpolation: Literal[
            "linear", "ease_in", "ease_out", "ease_in_out", "constant"
        ] = "linear",
        track_mask: object = None,
    ) -> Mapping[str, object]:
        torch, management = _runtime()
        start_x_px, start_y_px = start_x * width, start_y * height
        mid_x_px, mid_y_px = mid_x * width, mid_y * height
        end_x_px, end_y_px = end_x * width, end_y * height
        spread = track_spread * (width + height) / 2
        time = torch.linspace(0, 1, num_frames, device=management.intermediate_device())
        if interpolation == "constant":
            values = torch.zeros_like(time)
        elif interpolation == "linear":
            values = time
        elif interpolation == "ease_in":
            values = time**2
        elif interpolation == "ease_out":
            values = 1 - (1 - time) ** 2
        elif interpolation == "ease_in_out":
            values = time * time * (3 - 2 * time)

        if bezier:
            inverse = 1 - values
            x_positions = (
                inverse**2 * start_x_px + 2 * inverse * values * mid_x_px + values**2 * end_x_px
            )
            y_positions = (
                inverse**2 * start_y_px + 2 * inverse * values * mid_y_px + values**2 * end_y_px
            )
            tangent_x = 2 * inverse * (mid_x_px - start_x_px) + 2 * values * (end_x_px - mid_x_px)
            tangent_y = 2 * inverse * (mid_y_px - start_y_px) + 2 * values * (end_y_px - mid_y_px)
        else:
            x_positions = start_x_px + (end_x_px - start_x_px) * values
            y_positions = start_y_px + (end_y_px - start_y_px) * values
            tangent_x = torch.full_like(time, end_x_px - start_x_px)
            tangent_y = torch.full_like(time, end_y_px - start_y_px)

        tracks: list[list[list[float]]] = []
        for frame in range(num_frames):
            tx, ty = float(tangent_x[frame].item()), float(tangent_y[frame].item())
            length = (tx**2 + ty**2) ** 0.5
            perpendicular: tuple[float, float] = (
                (-ty / length, tx / length) if length > 0 else (1.0, 0.0)
            )
            tracks.append(
                [
                    [
                        float(x_positions[frame].item())
                        + perpendicular[0] * (track - (num_tracks - 1) / 2) * spread,
                        float(y_positions[frame].item())
                        + perpendicular[1] * (track - (num_tracks - 1) / 2) * spread,
                    ]
                    for track in range(num_tracks)
                ]
            )
        path = torch.tensor(tracks, dtype=torch.float32, device=management.intermediate_device())
        visible = _visibility(track_mask, num_frames, num_tracks, torch, path.device)
        return cls.outputs(
            points=Points(
                width,
                height,
                tuple(
                    tuple(
                        Point(x, y, bool(visible[frame, 0 if track_mask is not None else index]))
                        for index, (x, y) in enumerate(frame_tracks)
                    )
                    for frame, frame_tracks in enumerate(tracks)
                ),
            ),
            track_length=num_frames,
        )


class WanMoveConcatTrack(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.wan_move_concat_track",
            category=_CATEGORY,
            body=(
                Input("tracks_1", _POINTS),
                Input("tracks_2", _POINTS, required=False),
                Output("points", _POINTS, preview=True),
            ),
            display_name="WanMove Concatenate Track",
        )
        return _points_replacement(schema, "WanMoveConcatTrack")

    @classmethod
    def execute(cls, *, tracks_1: object, tracks_2: object = None) -> Mapping[str, object]:
        first = coerce_points(tracks_1)
        if tracks_2 is None:
            return cls.outputs(points=first)
        second = coerce_points(tracks_2).scaled(first.width, first.height)
        length = max(len(first.frames), len(second.frames))
        if len(first.frames) not in (1, length) or len(second.frames) not in (1, length):
            raise ValueError("points must have one frame or the same number of frames")
        return cls.outputs(
            points=Points(
                first.width,
                first.height,
                tuple(
                    first.frames[0 if len(first.frames) == 1 else index]
                    + second.frames[0 if len(second.frames) == 1 else index]
                    for index in range(length)
                ),
            )
        )
