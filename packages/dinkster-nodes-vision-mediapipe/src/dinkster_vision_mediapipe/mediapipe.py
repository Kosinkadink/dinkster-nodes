"""Face region masks from shared pose topology."""

from __future__ import annotations

import importlib
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    MASK_TYPE,
    POSE_TYPE,
    BooleanWidget,
    Choice,
    Input,
    Node,
    NodeSchema,
    Option,
    Output,
    Record,
    TypeExpr,
    initialize_inference_process,
    with_identity_replacement,
)
from dinkster_pack_helpers.pose import Pose, ordered_rings

_MASK_REGIONS = ("face_oval", "lips", "left_eye", "right_eye", "irises")


class MediaPipeFaceMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.mediapipe.media_pipe_face_mask",
            display_name="Draw Face Mask (MediaPipe)",
            category="image/detection",
            description="Draws a mask from face landmarks.",
            search_terms=(
                "face",
                "facial",
                "mediapipe",
                "face mask",
                "blazeface",
                "face detection",
            ),
            body=(
                Input(
                    "face_landmarks", TypeExpr.list_of(TypeExpr.concrete(POSE_TYPE)), label="pose"
                ),
                Choice(
                    "regions",
                    options=(
                        Option("all"),
                        Option(
                            "custom",
                            rows=tuple(
                                Input(
                                    region,
                                    TypeExpr.concrete(CORE_BOOLEAN),
                                    default=region == "face_oval",
                                    widget=BooleanWidget(label_on="on", label_off="off"),
                                    tooltip=f"Include the '{region}' region in the mask.",
                                )
                                for region in _MASK_REGIONS
                            ),
                        ),
                    ),
                    tooltip="'all' = union of face_oval+lips+eyes+irises. "
                    "'custom' = toggle each region individually.",
                ),
                Output("MASK", TypeExpr.concrete(MASK_TYPE)),
            ),
        )
        return with_identity_replacement(schema, "MediaPipeFaceMask")

    @classmethod
    def execute(cls, *, face_landmarks: list[Pose], regions: Record) -> Any:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        np = importlib.import_module("numpy")
        image_module = importlib.import_module("PIL.Image")
        image_draw = importlib.import_module("PIL.ImageDraw")
        management = importlib.import_module("dinkster_inference.model_management")
        picked = (
            [region for region in _MASK_REGIONS if regions.get(region, False)]
            if regions.key == "custom"
            else _MASK_REGIONS
        )
        if not face_landmarks:
            raise ValueError("pose must contain at least one frame")
        height, width = face_landmarks[0].canvas_height, face_landmarks[0].canvas_width
        masks = np.zeros((len(face_landmarks), height, width), dtype=np.uint8)
        for index, frame in enumerate(face_landmarks):
            if (frame.canvas_height, frame.canvas_width) != (height, width):
                raise ValueError("all pose frames must use the same canvas dimensions")
            canvas = image_module.new("L", (width, height), 0)
            draw = image_draw.Draw(canvas)
            for skeleton in frame.skeletons:
                if skeleton.kind != "face":
                    continue
                sets = dict(skeleton.connection_sets)
                rings = [ring for region in picked for ring in ordered_rings(sets.get(region, ()))]
                for ring in rings:
                    points = [skeleton.keypoints[i] for i in ring]
                    if any(point is None for point in points):
                        continue
                    xy = [
                        (point.x * width, point.y * height)
                        if skeleton.normalized
                        else (point.x, point.y)
                        for point in points
                        if point is not None
                    ]
                    if len(xy) >= 3:
                        draw.polygon(xy, fill=255)
            masks[index] = np.asarray(canvas)
        result = (
            torch.from_numpy(masks)
            .to(device=management.intermediate_device(), dtype=management.intermediate_dtype())
            .div_(255.0)
        )
        return cls.outputs(MASK=result)
