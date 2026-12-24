"""Common geometry consumers preserve cameras, maps and source data."""

from typing import Any

import pytest
import torch
from dinkster_3d.depth_geometry import GeometryToMesh, RenderGeometry
from dinkster_api.v1 import GEOMETRY_TYPE, TypeRegistry, register_vision_packet_types


@pytest.mark.parametrize("point_map", (False, True))
def test_mesh_uses_points_or_selected_depth_camera_without_mutation(point_map: bool) -> None:
    packet: dict[str, Any] = {
        "image": torch.arange(90, dtype=torch.float32).reshape(2, 3, 5, 3) / 90,
        "depth": torch.full((2, 3, 5), 4.0),
        "intrinsics": torch.tensor([[2.0, 0, 1], [0, 4, 1], [0, 0, 1]]).repeat(2, 1, 1),
        "extrinsics": torch.tensor(
            [
                [[1.0, 0, 0, 7], [0, 1, 0, 11], [0, 0, 1, 13]],
                [[0.0, -1, 0, 3], [1, 0, 0, -5], [0, 0, 1, 2]],
            ]
        ),
        "confidence": torch.full((2, 3, 5), 7.0),
        "sky": torch.zeros(2, 3, 5),
    }
    if point_map:
        yy, xx = torch.meshgrid(torch.arange(3.0), torch.arange(5.0), indexing="ij")
        packet["points"] = torch.stack((yy + 4, 5 - 2 * xx, torch.full_like(xx, 2)), -1).repeat(
            2, 1, 1, 1
        )
        # A point map takes priority over a conflicting depth camera.
        packet["intrinsics"] = torch.eye(3).repeat(2, 1, 1)
    registry = TypeRegistry()
    register_vision_packet_types(registry, type_ids=(GEOMETRY_TYPE,))
    spec = registry.spec(GEOMETRY_TYPE)
    before = spec.encode(packet)
    mesh: Any = GeometryToMesh.execute(
        geometry=spec.decode(before),
        batch_index=1,
        decimation=2,
        discontinuity_threshold=0,
    )["MESH"]
    torch.testing.assert_close(
        mesh.vertices,
        torch.tensor(
            [
                [
                    [4.0, -5.0, -2.0],
                    [4.0, -1.0, -2.0],
                    [4.0, 3.0, -2.0],
                    [6.0, -5.0, -2.0],
                    [6.0, -1.0, -2.0],
                    [6.0, 3.0, -2.0],
                ]
            ]
        ),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        mesh.faces, torch.tensor([[[0, 4, 1], [1, 5, 2], [0, 3, 4], [1, 4, 5]]])
    )
    torch.testing.assert_close(mesh.texture, packet["image"][1:2])
    assert spec.encode(packet) == before
    with pytest.raises(ValueError, match="empty mesh"):
        GeometryToMesh.execute(geometry=packet | {"sky": torch.ones(2, 3, 5)})


def test_views_keep_depth_contrast_normal_conventions_and_missing_data_messages() -> None:
    depth = torch.tensor([[[1.0, 2.0, 4.0, 0.0, float("nan")]]])
    packet = {"depth": depth}
    result: Any = RenderGeometry.execute(geometry=packet)["IMAGE"]
    middle = (0.5 - 0.2505) / (0.999 - 0.2505)
    expected = torch.tensor([1.0, middle, 0, 0, 0])[None, None, :, None].expand(1, 1, 5, 3)
    torch.testing.assert_close(result, expected)
    normal = torch.tensor([[[[0.2, -0.6, 0.8]]]])
    for output, expected_normal in (
        ("normal_opengl", [0.6, 0.8, 0.1]),
        ("normal_directx", [0.6, 0.2, 0.1]),
    ):
        rendered: Any = RenderGeometry.execute(geometry={"normal": normal}, output=output)["IMAGE"]
        torch.testing.assert_close(rendered, torch.tensor(expected_normal)[None, None, None])
    for output, missing in (("mask", "mask"), ("sky_mask", "sky"), ("confidence", "confidence")):
        with pytest.raises(ValueError, match=f"no {missing}"):
            RenderGeometry.execute(geometry=packet, output=output)
