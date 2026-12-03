"""Observable mask coverage and tracked identity through region operations."""

import numpy as np
from dinkster_api.v1 import PackedRegionMask, Region, RegionItem, Regions
from dinkster_image.detection import (
    CreateRegion,
    FilterRegions,
    RegionInformation,
    RegionsToMasks,
    SortRegions,
)


def test_region_coordinates_preserve_fractional_centers_and_frame_order() -> None:
    regions = Regions(
        (
            (
                RegionItem(Region(-3.5, 7.25, 5.5, 2.5)),
                RegionItem(Region(10.25, -2.5, 1.5, 9.5)),
            ),
            (),
            (RegionItem(Region(8, 12, 3, 0)),),
        )
    )
    result = RegionInformation.execute(regions=regions)
    assert result["x"] == [[-3.5, 10.25], [], [8.0]]
    assert result["y"] == [[7.25, -2.5], [], [12.0]]
    assert result["width"] == [[5.5, 1.5], [], [3.0]]
    assert result["height"] == [[2.5, 9.5], [], [0.0]]
    assert result["center_x"] == [[-0.75, 11.0], [], [9.5]]
    assert result["center_y"] == [[8.5, 2.25], [], [12.0]]


def test_box_only_region_fills_its_clipped_box() -> None:
    regions = CreateRegion.execute(x=-1.5, y=1.25, width=5.0, height=2.0)["regions"]
    result = RegionsToMasks.execute(regions=regions, width=7, height=5)
    expected = np.zeros((1, 5, 7), dtype=np.float32)
    expected[:, 1:4, :4] = 1
    np.testing.assert_array_equal(result["combined"], expected)
    np.testing.assert_array_equal(result["masks"][0][0], expected)


def test_tracked_regions_keep_identity_across_frames_and_selection() -> None:
    regions = Regions(
        (
            (
                RegionItem(
                    Region(0, 0, 2, 1),
                    "cat",
                    0.9,
                    PackedRegionMask(b"\x03\x00", 2, 8),
                    17,
                    {"future": "first", "colors": ["#123456"]},
                ),
                RegionItem(Region(5, 1, 1, 1), "dog", 0.8, track_id=4),
            ),
            (
                RegionItem(
                    Region(2, 0, 2, 1),
                    "cat",
                    0.6,
                    PackedRegionMask(b"\x0c\x00", 2, 8),
                    17,
                    {"future": "second", "colors": ["#abcdef"]},
                ),
                RegionItem(Region(6, 1, 1, 1), "dog", 0.95, track_id=4),
            ),
        ),
        (2, 8),
    )
    ordered = SortRegions.execute(regions=regions, key="score")["regions"]
    selected = FilterRegions.execute(regions=ordered, labels="cat")["regions"]
    assert [frame[0].track_id for frame in selected.frames] == [17, 17]
    assert [dict(frame[0].properties) for frame in selected.frames] == [
        {"future": "first", "colors": ("#123456",)},
        {"future": "second", "colors": ("#abcdef",)},
    ]
    result = RegionsToMasks.execute(regions=selected)
    expected = np.zeros((2, 2, 8), dtype=np.float32)
    expected[0, 0, :2] = 1
    expected[1, 0, 2:4] = 1
    np.testing.assert_array_equal(result["combined"], expected)
