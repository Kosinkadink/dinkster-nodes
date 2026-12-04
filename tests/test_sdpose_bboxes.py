"""Public face-box geometry and per-frame rectangle values."""

import copy

import pytest
from dinkster_api.v1 import Region, RegionItem, Regions
from dinkster_vision_sdpose.sdpose import SDPoseFaceBBoxes


@pytest.mark.parametrize(
    ("scale", "square", "expected"),
    (
        (1.0, False, Region(8, 8, 16, 4)),
        (4.0, False, Region(0, 5, 32, 8)),
        (4.0, True, Region(0, 0, 32, 32)),
    ),
)
def test_face_bbox_area_scale_and_asymmetric_vertical_expansion(
    scale: float, square: bool, expected: Region
) -> None:
    keypoints = [
        {
            "canvas_width": 64,
            "canvas_height": 32,
            "people": [{"face_keypoints_2d": [8, 8, -2, 24, 12, 0]}],
        }
    ]
    before = copy.deepcopy(keypoints)
    assert SDPoseFaceBBoxes.execute(keypoints=keypoints, scale=scale, force_square=square) == {
        "bboxes": Regions(((RegionItem(expected, "face"),),), (32, 64))
    }
    assert keypoints == before


def test_face_boxes_keep_frame_person_order_and_reanchor_square_at_edge() -> None:
    keypoints = [
        {
            "canvas_width": 64,
            "canvas_height": 32,
            "people": [
                {},
                {"face_keypoints_2d": None},
                {"face_keypoints_2d": []},
                {"face_keypoints_2d": [48, 24, 0, 60, 28, 0]},
                {"face_keypoints_2d": [4, 2, 1, 8, 14, 1]},
                {"face_keypoints_2d": [5, 9, 1, 5, 17, 1]},
            ],
        },
        {"canvas_width": 32, "canvas_height": 64, "people": []},
    ]
    assert SDPoseFaceBBoxes.execute(keypoints=keypoints, scale=1, force_square=True) == {
        "bboxes": Regions(
            (
                (
                    RegionItem(Region(48, 20, 12, 12), "face"),
                    RegionItem(Region(0, 2, 12, 12), "face"),
                ),
                (),
            ),
            (32, 64),
        )
    }
    assert SDPoseFaceBBoxes.execute(keypoints=[], scale=1, force_square=False) == {
        "bboxes": Regions(())
    }
