"""CPU Wan Move visualization behavior."""

from __future__ import annotations

import torch
from dinkster_api.v1 import Point, Points
from dinkster_wan.wan_move_visualize import WanMoveVisualizeTracks


def test_visualization_draws_tracks_without_mutating_sources() -> None:
    images = torch.zeros((2, 8, 8, 3))
    tracks = Points(16, 4, ((Point(4, 1),), (Point(10, 1),)))
    before = images.clone()
    result = WanMoveVisualizeTracks.execute(
        images=images, tracks=tracks, line_resolution=24, circle_size=1, opacity=1.0, line_width=2
    )["IMAGE"]
    assert result.shape == images.shape and result.dtype is torch.float32
    assert result[0].sum() > 0 and result[1].sum() > 0
    assert torch.equal(images, before)


def test_visualization_blends_trail_over_circle_instead_of_replacing_it() -> None:
    result = WanMoveVisualizeTracks.execute(
        images=torch.zeros(2, 8, 8, 3),
        tracks=Points(8, 8, ((Point(2, 2),), (Point(3, 2),))),
        line_resolution=2,
        circle_size=1,
        opacity=0.5,
        line_width=1,
    )["IMAGE"]
    assert torch.equal(result[1, 2, 3], torch.tensor([76.0, 114.0, 190.0]) / 255.0)


def test_visualization_absent_tracks_is_identity() -> None:
    images = torch.arange(24, dtype=torch.float32).reshape(1, 2, 4, 3) / 24
    assert (
        WanMoveVisualizeTracks.execute(
            images=images, tracks=None, line_resolution=1, circle_size=1, opacity=0.0, line_width=1
        )["IMAGE"]
        is images
    )
