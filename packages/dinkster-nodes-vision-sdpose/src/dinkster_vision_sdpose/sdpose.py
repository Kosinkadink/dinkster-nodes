"""Face boxes from shared body or face pose frames."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_FLOAT,
    POSE_TYPE,
    REGION_TYPE,
    BooleanWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Region,
    RegionItem,
    Regions,
    TypeExpr,
    with_identity_replacement,
)
from dinkster_pack_helpers.pose import Pose


def _face_bbox(kp2ds: Any, scale: float, image_shape: tuple[int, int]) -> list[int]:
    np = importlib.import_module("numpy")
    h, w = image_shape
    face = kp2ds.copy()[1:] * (w, h)
    min_x, min_y = np.min(face, axis=0)
    max_x, max_y = np.max(face, axis=0)
    width, height = max_x - min_x, max_y - min_y
    if width <= 0 or height <= 0:
        return [0, 0, 0, 0]
    area = width * height * scale
    new_width = np.sqrt(area * (width / height))
    new_height = np.sqrt(area * (height / width))
    dx, dy = (new_width - width) / 2, (new_height - height) / 4
    return [
        int(max(min_x - dx, 0)),
        int(min(max_x + dx, w)),
        int(max(min_y - 3 * dy, 0)),
        int(min(max_y + dy, h)),
    ]


class SDPoseFaceBBoxes(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.sdpose.sd_pose_face_b_boxes",
            display_name="SDPose Face Bounding Boxes",
            category="image/detection",
            search_terms=(
                "face bbox",
                "face bounding box",
                "pose",
                "keypoints",
                "box",
                "bbox",
                "bounding box",
                "detection",
                "region",
                "segs",
            ),
            body=(
                Input("keypoints", TypeExpr.list_of(TypeExpr.concrete(POSE_TYPE)), label="pose"),
                Input(
                    "scale",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=1.5,
                    widget=NumberWidget(min=1.0, max=10.0, step=0.1),
                    tooltip="Multiplier for the bounding box area around each detected face.",
                ),
                Input(
                    "force_square",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    default=True,
                    tooltip="Expand the shorter bbox axis so the crop region is always square.",
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Output("bboxes", TypeExpr.concrete(REGION_TYPE), label="regions"),
            ),
        )
        return with_identity_replacement(schema, "SDPoseFaceBBoxes")

    @classmethod
    def execute(
        cls, *, keypoints: list[Pose], scale: float, force_square: bool
    ) -> Mapping[str, object]:
        np = importlib.import_module("numpy")
        all_bboxes: list[tuple[RegionItem, ...]] = []
        for frame in keypoints:
            h, w = frame.canvas_height, frame.canvas_width
            frame_bboxes: list[RegionItem] = []
            for skeleton in frame.skeletons:
                if skeleton.kind != "face":
                    continue
                face_xy = np.array(
                    [(point.x, point.y) for point in skeleton.keypoints if point is not None],
                    dtype=np.float32,
                )
                if len(face_xy) < 2:
                    continue
                if skeleton.normalized:
                    face_xy = face_xy * np.array([w, h], dtype=np.float32)
                normalized = face_xy / np.array([w, h], dtype=np.float32)
                padded = np.vstack([np.zeros((1, 2), dtype=np.float32), normalized])
                x1, x2, y1, y2 = _face_bbox(padded, scale, (h, w))
                if x2 > x1 and y2 > y1:
                    if force_square:
                        bw, bh = x2 - x1, y2 - y1
                        if bw != bh:
                            side = max(bw, bh)
                            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                            half = side // 2
                            x1, y1 = max(0, cx - half), max(0, cy - half)
                            x2, y2 = min(w, x1 + side), min(h, y1 + side)
                            x1, y1 = max(0, x2 - side), max(0, y2 - side)
                    frame_bboxes.append(RegionItem(Region(x1, y1, x2 - x1, y2 - y1), "face"))
            all_bboxes.append(tuple(frame_bboxes))
        size = (keypoints[0].canvas_height, keypoints[0].canvas_width) if keypoints else None
        return cls.outputs(bboxes=Regions(tuple(all_bboxes), size))
