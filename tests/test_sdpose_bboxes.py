"""Public face-box geometry and per-frame rectangle values."""

import copy

import pytest
from dinkster_api.v1 import Region, RegionItem, Regions
from dinkster_pack_helpers.pose import Pose, PoseKeypoint, PoseSkeleton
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
        Pose(
            64,
            32,
            (
                PoseSkeleton(
                    "face", "test", 0, False, (PoseKeypoint(8, 8), None, PoseKeypoint(24, 12)), ()
                ),
            ),
        )
    ]
    before = copy.deepcopy(keypoints)
    assert SDPoseFaceBBoxes.execute(keypoints=keypoints, scale=scale, force_square=square) == {
        "bboxes": Regions(((RegionItem(expected, "face"),),), (32, 64))
    }
    assert keypoints == before


def test_face_boxes_keep_frame_person_order_and_reanchor_square_at_edge() -> None:
    keypoints = [
        Pose(
            64,
            32,
            tuple(
                PoseSkeleton(
                    "face",
                    "test",
                    index,
                    True,
                    tuple(PoseKeypoint(x / 64, y / 32) for x, y in points) or (None,),
                    (),
                )
                for index, points in enumerate(
                    ((), ((48, 24), (60, 28)), ((4, 2), (8, 14)), ((5, 9), (5, 17)))
                )
            ),
        ),
        Pose(32, 64, ()),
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
