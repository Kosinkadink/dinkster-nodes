"""Observable ambient occlusion, controls and counted mesh batches."""

from __future__ import annotations

import pytest
import torch
from dinkster_3d.mesh_bake import BakeAmbientOcclusion, BakeNormalMapFromMesh
from dinkster_3d.mesh_view_bake import BakeTextureFromViews
from dinkster_api.v1 import TriangleMeshBatch


def plane(z: float = 0.0, extent: float = 1.0) -> TriangleMeshBatch:
    return TriangleMeshBatch(
        vertices=torch.tensor(
            [
                [
                    [-extent, -extent, z],
                    [extent, -extent, z],
                    [extent, extent, z],
                    [-extent, extent, z],
                ]
            ]
        ),
        faces=torch.tensor([[[0, 1, 2], [0, 2, 3]]]),
        uvs=torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]]),
    )


def bake(low: TriangleMeshBatch, high: TriangleMeshBatch, **overrides: object) -> torch.Tensor:
    parameters = dict(resolution=64, samples=16, max_distance=0.5, strength=1.0, bias=0.001)
    parameters.update(overrides)
    torch.manual_seed(749)
    return BakeAmbientOcclusion.execute(low_poly=low, high_poly=high, **parameters)["IMAGE"]


def test_view_bake_preserves_unedited_base_and_blends_ordered_views() -> None:
    mesh = plane()
    mesh.texture = torch.tensor([0.7, 0.1, 0.2]).expand(1, 32, 32, 3).clone()
    original = mesh.texture.clone()
    images = torch.stack(
        [
            torch.tensor([0.0, 0.8, 0.2]).expand(64, 80, 3),
            torch.tensor([0.2, 0.0, 0.6]).expand(64, 80, 3),
        ]
    )
    camera = dict(
        position=dict(x=0.0, y=0.0, z=3.0),
        target=dict(x=0.0, y=0.0, z=0.0),
        cameraType="orthographic",
        frustum=dict(top=1.2, bottom=-1.2),
    )
    mask = torch.zeros(1, 64, 80)
    mask[:, :, 40:] = 1
    result = BakeTextureFromViews.execute(
        mesh=mesh,
        images=images,
        resolution=0,
        blend_exponent=4.0,
        camera_info=[camera, camera],
        mask=mask,
    )
    torch.testing.assert_close(result["IMAGE"][0, 8:24, 4:12], original[0, 8:24, 4:12])
    expected = torch.tensor([0.1, 0.4, 0.4]).expand(16, 8, 3)
    torch.testing.assert_close(result["IMAGE"][0, 8:24, 20:28], expected)
    assert torch.count_nonzero(result["MASK"][0, 8:24, 4:12]) == 0
    assert result["MASK"][0, 8:24, 20:28].min() > 0
    torch.testing.assert_close(mesh.texture, original, rtol=0, atol=0)


def test_ambient_occlusion_rays_repeat_whatever_the_global_stream_holds() -> None:
    low = plane()
    roof = plane(0.25, 0.3)
    high = TriangleMeshBatch(
        vertices=torch.cat([low.vertices, roof.vertices], dim=1),
        faces=torch.cat([low.faces, roof.faces + 4], dim=1),
    )
    parameters = dict(resolution=32, samples=8, max_distance=0.5, strength=1.0, bias=0.001)
    images = []
    for global_seed in (1, 2, 3):
        torch.manual_seed(global_seed)
        before = torch.get_rng_state()
        images.append(
            BakeAmbientOcclusion.execute(low_poly=low, high_poly=high, **parameters)["IMAGE"]
        )
        assert torch.equal(torch.get_rng_state(), before)
    # Some rays reach the roof and some miss it, so the image depends on the rays drawn.
    assert 0.05 < images[0].mean() < 0.95
    assert torch.equal(images[0], images[1]) and torch.equal(images[0], images[2])


def test_ambient_occlusion_distance_strength_and_gutters() -> None:
    low = plane()
    high = plane(0.25, 4.0)
    # Keep the original surface in the high mesh so projection cannot jump to the roof.
    high.vertices = torch.cat([low.vertices, high.vertices], dim=1)
    high.faces = torch.cat([low.faces, high.faces + 4], dim=1)
    high.uvs = None
    open_surface = bake(low, low)
    torch.testing.assert_close(open_surface, torch.ones_like(open_surface), rtol=0, atol=0)
    occluded = bake(low, high)
    assert occluded.mean() < 0.15
    short = bake(low, high, max_distance=0.01)
    torch.testing.assert_close(short, torch.ones_like(short), rtol=0, atol=0)
    half = bake(low, high, strength=0.5)
    torch.testing.assert_close(half, (occluded + 1.0) / 2.0, rtol=0, atol=0)
    low.uvs = low.uvs * 0.4 + 0.3
    gutters = bake(low, high)
    assert gutters[0, 0, 0].mean() < 0.15
    assert gutters.shape == (1, 64, 64, 3) and gutters.device.type == "cpu"
    lifted = bake(low, high, bias=0.1)
    torch.testing.assert_close(lifted, torch.ones_like(lifted), rtol=0, atol=0)
    low.normals = torch.tensor([[[0.0, 0.0, -1.0]] * 4])
    downward = bake(low, high)
    torch.testing.assert_close(downward, torch.ones_like(downward), rtol=0, atol=0)


def test_ambient_occlusion_ragged_empty_and_shared_high_mesh() -> None:
    low = plane()
    low.vertices = low.vertices.repeat(2, 1, 1)
    low.faces = low.faces.repeat(2, 1, 1)
    low.uvs = low.uvs.repeat(2, 1, 1)
    low.vertex_counts = torch.tensor([4, 3])
    low.face_counts = torch.tensor([2, 0])
    result = bake(low, plane())
    assert result.shape == (2, 64, 64, 3)
    torch.testing.assert_close(result, torch.ones_like(result), rtol=0, atol=0)
    low.uvs = None
    with pytest.raises(ValueError, match="low_poly has no UVs"):
        bake(low, plane())


def test_normal_bake_tangent_handedness_fallback_and_counted_batches() -> None:
    low, high = plane(), plane(2.0)
    high.normals = torch.tensor([[[0.0, 0.6, 0.8]] * 4])
    low.uvs = low.uvs * 0.4 + 0.2
    # The high plane is outside the cage: nearest-surface fallback still retains +Y.
    image = BakeNormalMapFromMesh.execute(low_poly=low, high_poly=high, resolution=64)["IMAGE"]
    expected = torch.tensor([0.5, 0.8, 0.9]).expand(1, 64, 64, 3)
    torch.testing.assert_close(image, expected)
    low.uvs[..., 1] = 1.0 - low.uvs[..., 1]
    mirrored = BakeNormalMapFromMesh.execute(low_poly=low, high_poly=high, resolution=64)["IMAGE"]
    torch.testing.assert_close(mirrored, torch.tensor([0.5, 0.2, 0.9]).expand_as(mirrored))
    low.vertices = low.vertices.repeat(3, 1, 1)
    low.faces = low.faces.repeat(3, 1, 1)
    low.uvs = low.uvs.repeat(3, 1, 1)
    low.vertex_counts, low.face_counts = torch.tensor([4, 4, 3]), torch.tensor([2, 2, 0])
    result = BakeNormalMapFromMesh.execute(low_poly=low, high_poly=high, resolution=64)["IMAGE"]
    torch.testing.assert_close(result[:2], mirrored.expand(2, -1, -1, -1))
    torch.testing.assert_close(result[2], torch.full((64, 64, 3), 0.5))
    low.uvs = None
    with pytest.raises(ValueError, match="low_poly has no UVs"):
        BakeNormalMapFromMesh.execute(low_poly=low, high_poly=high, resolution=64)


def test_normal_bake_cage_and_backfaces() -> None:
    low, high = plane(), plane()
    low.normals = torch.tensor([[[0.0, 0.0, 1.0]] * 4])
    roof = plane(0.15)
    high.vertices = torch.cat([high.vertices, roof.vertices], dim=1)
    high.faces = torch.cat([high.faces, roof.faces.flip(-1) + 4], dim=1)
    high.normals = torch.tensor([[[0.0, 0.0, 1.0]] * 4 + [[0.6, 0.0, 0.8]] * 4])

    def run(cage: float, cull: bool) -> torch.Tensor:
        return BakeNormalMapFromMesh.execute(
            low_poly=low,
            high_poly=high,
            resolution=64,
            cage_distance=cage,
            ignore_backfaces=cull,
        )["IMAGE"]

    front = run(0.1, True)
    torch.testing.assert_close(front, torch.tensor([0.5, 0.5, 1.0]).expand_as(front))
    both = run(0.1, False)
    torch.testing.assert_close(both, torch.tensor([0.8, 0.5, 0.9]).expand_as(both))
    narrow = run(0.001, False)
    torch.testing.assert_close(narrow, front)
    high.normals[..., 2] = -1.0
    safe = run(0.1, False)
    torch.testing.assert_close(safe, front)
