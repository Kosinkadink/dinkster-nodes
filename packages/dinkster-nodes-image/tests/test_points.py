"""Text coordinates remain usable alongside per-frame point values."""

import pytest
from dinkster_api.v1 import Point, Points
from dinkster_image.points import PointsAlongPath, PointsToText, TextToPoints


@pytest.mark.parametrize(
    ("text", "frames"),
    (
        ("12,30;200,40", ((Point(12, 30), Point(200, 40)),)),
        ('[{"x":12,"y":30},{"x":200,"y":40}]', ((Point(12, 30), Point(200, 40)),)),
        (
            '[[{"x":12,"y":30,"visible":false}],[],[{"x":16,"y":20}]]',
            ((Point(12, 30, False),), (), (Point(16, 20),)),
        ),
    ),
)
def test_text_points_round_trip_keeps_order_frames_visibility_and_size(text, frames) -> None:
    points = TextToPoints.execute(text=text, width=320, height=80)["points"]
    assert points == Points(320, 80, frames)
    written = PointsToText.execute(points=points)
    assert TextToPoints.execute(**written)["points"] == points


def test_path_produces_one_position_per_frame_with_optional_smoothing() -> None:
    path = Points(320, 80, ((Point(0, 0), Point(40, 60), Point(200, 0)),))
    straight = PointsAlongPath.execute(points=path, frames=5, smooth=False)["points"]
    curved = PointsAlongPath.execute(points=path, frames=5, smooth=True)["points"]
    assert straight == Points(
        320,
        80,
        tuple(
            (point,)
            for point in (Point(0, 0), Point(20, 30), Point(40, 60), Point(120, 30), Point(200, 0))
        ),
    )
    for frame, expected in zip(
        curved.frames,
        ((0, 0), (8.75, 41.25), (40, 60), (108.75, 41.25), (200, 0)),
        strict=True,
    ):
        (point,) = frame
        assert (point.x, point.y) == pytest.approx(expected, abs=1e-12)
    assert PointsAlongPath.execute(points=path, frames=1)["points"].frames == ((Point(0, 0),),)
    still = Points(100, 50, ((Point(9, 7),),))
    assert PointsAlongPath.execute(points=still, frames=3)["points"].frames == (
        (Point(9, 7),),
        (Point(9, 7),),
        (Point(9, 7),),
    )
