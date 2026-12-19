"""Ordered camera rigs and target-centered orbit construction."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    LOAD3D_CAMERA_TYPE,
    ComboWidget,
    Group,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Output,
    TypeExpr,
    with_identity_replacement,
)


def camera_list(value: Any) -> list[dict[str, Any]]:
    return cast("list[dict[str, Any]]", value) if isinstance(value, list) else [value]


def _xyz(value: Mapping[str, Any]) -> list[float]:
    return [float(value.get(axis, 0.0)) for axis in "xyz"]


def rotate_camera(
    camera: dict[str, Any], axis: tuple[float, float, float], angle: float
) -> dict[str, Any]:
    radians = math.radians(angle)
    cosine, sine = math.cos(radians), math.sin(radians)
    kx, ky, kz = axis

    def rotate(vector: list[float]) -> list[float]:
        dot = sum(a * v for a, v in zip(axis, vector, strict=True)) * (1.0 - cosine)
        x, y, z = vector
        return [
            x * cosine + (ky * z - kz * y) * sine + kx * dot,
            y * cosine + (kz * x - kx * z) * sine + ky * dot,
            z * cosine + (kx * y - ky * x) * sine + kz * dot,
        ]

    target = _xyz(camera.get("target", {}))
    relative = rotate(
        [p - t for p, t in zip(_xyz(camera.get("position", {})), target, strict=True)]
    )
    result = {
        **camera,
        "position": dict(
            zip("xyz", (r + t for r, t in zip(relative, target, strict=True)), strict=True)
        ),
        "up": dict(zip("xyz", rotate(_xyz(camera.get("up", {"y": 1.0}))), strict=True)),
    }
    quaternion = camera.get("quaternion")
    if quaternion:
        aw = math.cos(radians / 2)
        ax, ay, az = (k * math.sin(radians / 2) for k in axis)
        bw, bx, by, bz = (float(quaternion.get(k, 1.0 if k == "w" else 0.0)) for k in "wxyz")
        result["quaternion"] = {
            "x": aw * bx + ax * bw + ay * bz - az * by,
            "y": aw * by - ax * bz + ay * bw + az * bx,
            "z": aw * bz + ax * by - ay * bx + az * bw,
            "w": aw * bw - ax * bx - ay * by - az * bz,
        }
    return result


class CreateCameraOrbit(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.3d.create_camera_orbit",
                display_name="Create camera orbit",
                category="3d",
                description="Orbit each camera's target, optionally adding top and bottom views.",
                body=(
                    Input("camera_info", TypeExpr.concrete(LOAD3D_CAMERA_TYPE)),
                    Input(
                        "count",
                        TypeExpr.concrete(CORE_INT),
                        default=4,
                        widget=NumberWidget(min=1, max=64),
                    ),
                    *tuple(
                        Input(
                            name,
                            TypeExpr.concrete(CORE_FLOAT),
                            default=default,
                            widget=NumberWidget(min=-720.0, max=720.0, step=1.0),
                            tooltip="Whole turns omit the repeated final camera.",
                        )
                        for name, default in (("yaw", 360.0), ("pitch", 0.0))
                    ),
                    Input(
                        "poles",
                        TypeExpr.concrete(CORE_COMBO),
                        default="none",
                        widget=ComboWidget(("none", "top", "bottom", "top and bottom")),
                    ),
                    Output("camera_info", TypeExpr.concrete(LOAD3D_CAMERA_TYPE)),
                ),
            ),
            "CreateCameraOrbit",
        )

    @classmethod
    def execute(
        cls,
        *,
        camera_info: Any,
        count: int = 4,
        yaw: float = 360.0,
        pitch: float = 0.0,
        poles: str = "none",
    ) -> Mapping[str, object]:
        def step(angle: float) -> float:
            return angle / count if angle % 360.0 == 0.0 else angle / max(count - 1, 1)

        rig: list[dict[str, Any]] = []
        for base in camera_list(camera_info):
            position, target = _xyz(base.get("position", {})), _xyz(base.get("target", {}))
            fx, fy, fz = (t - p for p, t in zip(position, target, strict=True))
            ux, uy, uz = _xyz(base.get("up", {"y": 1.0}))
            if abs(fx * ux + fy * uy + fz * uz) >= 0.99 * math.hypot(fx, fy, fz) * math.hypot(
                ux, uy, uz
            ):
                ux, uy, uz = (
                    (0.0, 0.0, 1.0) if abs(fz) < 0.99 * math.hypot(fx, fy, fz) else (0.0, 1.0, 0.0)
                )
            ax, ay, az = uy * fz - uz * fy, uz * fx - ux * fz, ux * fy - uy * fx
            length = math.hypot(ax, ay, az)
            if length == 0.0:
                raise ValueError("Create camera orbit: position equals target; no view direction.")
            for index in range(count):
                camera = rotate_camera(
                    base, (ax / length, ay / length, az / length), step(pitch) * index
                )
                rig.append(rotate_camera(camera, (0.0, 1.0, 0.0), step(yaw) * index))
            distance = math.dist(position, target)
            back_x, back_z = target[0] - position[0], target[2] - position[2]
            if back_x == 0.0 and back_z == 0.0:
                back_x, back_z = ux, uz
            length = math.hypot(back_x, back_z)
            for sign, pole in ((1.0, "top"), (-1.0, "bottom")):
                if poles in (pole, "top and bottom"):
                    camera = {
                        k: v for k, v in base.items() if k not in ("quaternion", "useCustomUp")
                    }
                    camera["position"] = {
                        "x": target[0],
                        "y": target[1] + sign * distance,
                        "z": target[2],
                    }
                    camera["up"] = {"x": back_x / length, "y": 0.0, "z": back_z / length}
                    rig.append(camera)
        return cls.outputs(camera_info=rig)


class BatchCameras(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.3d.batch_cameras",
                display_name="Batch cameras",
                category="3d",
                description="Join cameras and orbits into one camera list, in input order.",
                body=(
                    Output("camera_info", TypeExpr.concrete(LOAD3D_CAMERA_TYPE), own_row=True),
                    Group(
                        "cameras",
                        value=Input("camera_info", TypeExpr.concrete(LOAD3D_CAMERA_TYPE)),
                        keys=Numbered("camera_info", start=1),
                        min_members=1,
                        max_members=50,
                    ),
                ),
            ),
            "BatchCameras",
        )

    @classmethod
    def execute(cls, *, cameras: Members[Item]) -> Mapping[str, object]:
        return cls.outputs(
            camera_info=[camera for item in cameras for camera in camera_list(item.value)]
        )
