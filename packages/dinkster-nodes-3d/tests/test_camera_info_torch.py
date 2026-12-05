"""Camera geometry and portable ordinary-host transport on CPU."""

from __future__ import annotations

import copy
import math
from typing import Any

import pytest
from dinkster_3d.camera_info import CreateCameraInfo
from dinkster_3d.camera_rig import BatchCameras, CreateCameraOrbit
from dinkster_api.v1 import Item, Members, Record


def _execute(mode: dict[str, Any], **overrides: Any) -> dict[str, Any]:
    values = dict(
        target_x=1.0,
        target_y=-2.0,
        target_z=3.0,
        roll=0.0,
        fov=47.0,
        zoom=1.7,
        camera_type="orthographic",
    )
    values.update(overrides)
    rows = {key: value for key, value in mode.items() if key != "mode"}
    return CreateCameraInfo.execute(mode=Record(mode["mode"], rows), **values)["camera_info"]


def test_orbit_translation_and_roll_preserve_source_inputs() -> None:
    mode = {"mode": "orbit", "yaw": 90.0, "pitch": 30.0, "distance": 6.0}
    original = copy.deepcopy(mode)
    camera = _execute(mode, roll=37.0)
    assert mode == original
    assert camera["position"] == pytest.approx({"x": 1 + 3 * math.sqrt(3), "y": 1, "z": 3})
    assert camera["target"] == {"x": 1, "y": -2, "z": 3}
    assert camera["fov"] == 47 and camera["zoom"] == 1.7
    assert camera["cameraType"] == "orthographic" and camera["useCustomUp"] is True
    # Independent camera axes for yaw=90, pitch=30, then local-Z roll.
    q = camera["quaternion"]
    half_roll = math.radians(37) / 2
    w = math.cos(math.pi / 12) / math.sqrt(2)
    x = -math.sin(math.pi / 12) / math.sqrt(2)
    y = math.cos(math.pi / 12) / math.sqrt(2)
    z = math.sin(math.pi / 12) / math.sqrt(2)
    assert q == pytest.approx(
        {
            "w": w * math.cos(half_roll) - z * math.sin(half_roll),
            "x": x * math.cos(half_roll) + y * math.sin(half_roll),
            "y": y * math.cos(half_roll) - x * math.sin(half_roll),
            "z": z * math.cos(half_roll) + w * math.sin(half_roll),
        },
        abs=1e-7,
    )


@pytest.mark.parametrize(
    ("position", "expected"),
    (
        ((1, -2, 7), {"w": 1, "x": 0, "y": 0, "z": 0}),
        ((1, -2, -1), {"w": 0, "x": 0, "y": 1, "z": 0}),
        ((1, 2, 3), {"w": 0, "x": 0, "y": math.sqrt(0.5), "z": math.sqrt(0.5)}),
        ((1, -6, 3), {"w": math.sqrt(0.5), "x": math.sqrt(0.5), "y": 0, "z": 0}),
    ),
)
def test_look_at_half_turn_and_vertical_fallback(
    position: tuple[int, ...], expected: dict[str, float]
) -> None:
    camera = _execute(
        dict(
            mode="look_at",
            **dict(zip(("position_x", "position_y", "position_z"), position, strict=True)),
        )
    )
    assert camera["quaternion"] == pytest.approx(expected, abs=1e-7)
    assert "useCustomUp" not in camera


def test_quaternion_normalization_ignores_target_and_roll() -> None:
    mode = dict(
        mode="quaternion",
        position_x=2.0,
        position_y=-4.0,
        position_z=7.0,
        quat_x=0.0,
        quat_y=2.0,
        quat_z=0.0,
        quat_w=2.0,
    )
    camera = _execute(
        mode,
        target_x=900,
        target_y=-800,
        target_z=700,
        roll=123,
    )
    assert camera["position"] == {"x": 2, "y": -4, "z": 7}
    assert camera["target"] == pytest.approx({"x": 1, "y": -4, "z": 7}, abs=1e-6)
    assert camera["quaternion"] == pytest.approx(
        {"x": 0, "y": math.sqrt(0.5), "z": 0, "w": math.sqrt(0.5)}, abs=1e-7
    )
    assert camera["useCustomUp"] is True
    mode.update(quat_y=0, quat_w=0)
    zero = _execute(mode)
    assert zero["quaternion"] == {"w": 0, "x": 0, "y": 0, "z": 0}
    assert zero["target"] == {"x": 2, "y": -4, "z": 6}


@pytest.mark.parametrize("kind", ["orbit", "look_at", "quaternion"])
def test_camera_frames_first_mesh_in_sphere_diameter_units(kind: str) -> None:
    import torch
    from dinkster_api.v1 import TriangleMeshBatch

    mesh = TriangleMeshBatch(
        vertices=torch.tensor(
            [[[2.0, -6.0, -5.0], [8.0, 2.0, 19.0], [float("nan"), 0, 0], [900, 800, 700]]]
        ),
        faces=torch.empty(1, 0, 3, dtype=torch.int32),
        vertex_counts=torch.tensor([3]),
        face_counts=torch.tensor([0]),
    )
    mode = dict(
        mode=kind,
        yaw=35.0,
        pitch=20.0,
        distance=3.0,
        position_x=1.0,
        position_y=-2.0,
        position_z=7.0,
        quat_x=0.0,
        quat_y=2.0,
        quat_z=0.0,
        quat_w=2.0,
    )
    local = _execute(mode)
    world = _execute(mode, mesh=mesh)
    for key in ("position", "target"):
        assert world[key] == pytest.approx(
            {
                axis: center + 26 * local[key][axis]
                for axis, center in zip("xyz", (5, -2, 7), strict=True)
            },
            abs=2e-5,
        )
    assert world["quaternion"] == pytest.approx(local["quaternion"], abs=1e-6)


def test_camera_orbit_and_batch_preserve_order_without_duplicate_turn_endpoint() -> None:
    camera = dict(
        position=dict(x=1.0, y=2.0, z=7.0),
        target=dict(x=1.0, y=2.0, z=3.0),
        zoom=1.0,
        cameraType="perspective",
    )
    original = copy.deepcopy(camera)
    orbit = CreateCameraOrbit.execute(
        camera_info=camera, count=4, yaw=360.0, pitch=0.0, poles="top and bottom"
    )["camera_info"]
    expected = [(1, 2, 7), (5, 2, 3), (1, 2, -1), (-3, 2, 3), (1, 6, 3), (1, -2, 3)]
    for view, position in zip(orbit, expected, strict=True):
        assert tuple(view["position"].values()) == pytest.approx(position)
        assert view["target"] == original["target"]
    assert orbit[-1]["up"] == {"x": 0.0, "y": 0.0, "z": -1.0}
    sweep = CreateCameraOrbit.execute(
        camera_info=camera, count=3, yaw=180.0, pitch=0.0, poles="none"
    )["camera_info"]
    assert sweep[-1]["position"] == pytest.approx({"x": 1, "y": 2, "z": -1})
    combined = BatchCameras.execute(
        cameras=Members((Item("camera_info1", sweep), Item("camera_info2", camera)))
    )["camera_info"]
    assert combined == [*sweep, camera]
    assert camera == original
