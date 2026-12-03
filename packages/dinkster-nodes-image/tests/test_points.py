"""Text coordinates remain usable alongside per-frame point values."""

import pytest
from dinkster_api.v1 import Point, Points
from dinkster_image.points import PointsToText, TextToPoints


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
