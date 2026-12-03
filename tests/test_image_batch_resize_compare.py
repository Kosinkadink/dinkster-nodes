from __future__ import annotations

from typing import cast

from dinkster_image.geometry import MakeRegion
from dinkster_image.types import Region


def test_region_preserves_bounding_box_coordinates() -> None:
    region = cast("Region", MakeRegion.execute(x=7, y=11, width=13, height=17)["region"])
    assert region.to_record() == {"x": 7, "y": 11, "width": 13, "height": 17}
