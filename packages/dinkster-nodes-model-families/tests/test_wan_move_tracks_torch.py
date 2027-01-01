"""Wan motion paths use shared source-sized points with per-frame visibility."""

import pytest
import torch
from dinkster_api.v1 import Point, Points
from dinkster_model_families.wan.wan_move_tracks import (
    GenerateTracks,
    WanMoveConcatTrack,
    WanMoveTracksFromCoords,
)


def test_track_text_retains_track_order_and_frame_mask() -> None:
    result = WanMoveTracksFromCoords.execute(
        track_coords=[
            "[{'x': 2, 'y': 3}, {'x': 5, 'y': 7}]",
            "[{'x': 11, 'y': 13}, {'x': 17, 'y': 19}]",
        ],
        track_mask=torch.tensor([[[0.0, 0.0]], [[0.0, 1.0]]]),
        width=320,
        height=80,
    )
    assert result["points"] == Points(
        320,
        80,
        ((Point(2, 3, False), Point(11, 13, False)), (Point(5, 7), Point(17, 19))),
    )
    assert result["track_length"] == 2


def test_generate_tracks_retains_perpendicular_spread_and_visibility() -> None:
    result = GenerateTracks.execute(
        width=200,
        height=100,
        start_x=0.0,
        start_y=0.0,
        end_x=1.0,
        end_y=0.0,
        num_frames=2,
        num_tracks=3,
        track_spread=0.1,
        track_mask=torch.tensor([[[1.0]], [[0.0]]]),
    )
    assert result["points"] == Points(
        200,
        100,
        (
            (Point(0, -15), Point(0, 0), Point(0, 15)),
            (Point(200, -15, False), Point(200, 0, False), Point(200, 15, False)),
        ),
    )


def test_concat_points_scales_source_pixels_and_repeats_a_still_frame() -> None:
    first = Points(200, 100, ((Point(10, 20),), (Point(30, 40, False),)))
    second = Points(400, 50, ((Point(100, 15),),))
    assert WanMoveConcatTrack.execute(tracks_1=first)["points"] is first
    assert WanMoveConcatTrack.execute(tracks_1=first, tracks_2=second)["points"] == Points(
        200, 100, ((Point(10, 20), Point(50, 30)), (Point(30, 40, False), Point(50, 30)))
    )


@pytest.mark.parametrize(
    ("interpolation", "midpoint"),
    (("linear", 50), ("ease_in", 25), ("ease_out", 75), ("ease_in_out", 50), ("constant", 0)),
)
def test_generate_tracks_timing_and_bezier(interpolation, midpoint) -> None:
    arguments = dict(
        width=100,
        height=200,
        start_x=0.0,
        start_y=0.0,
        end_x=1.0,
        end_y=0.0,
        num_frames=3,
        num_tracks=1,
        track_spread=0.0,
    )
    path = GenerateTracks.execute(**arguments, interpolation=interpolation)["points"]
    assert path.frames[1] == (Point(midpoint, 0),)
    bezier = GenerateTracks.execute(**arguments, bezier=True, mid_x=1.0, mid_y=0.5)["points"]
    assert bezier.frames[1] == (Point(75, 50),)
