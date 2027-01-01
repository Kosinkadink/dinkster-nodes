"""Native RT-DETR detection and bounding-box visualization."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    MODEL_TYPE,
    REGION_TYPE,
    ComboOption,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    Region,
    RegionItem,
    Regions,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE

_COCO_CLASSES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
)


class RTDETR_detect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.rtdetr.rtdetr_detect",
            display_name="Run Real-Time Detection (RT-DETR)",
            category="image/detection",
            search_terms=("box", "bbox", "bounding box", "detection", "region", "segs", "coco"),
            body=(
                Input("model", TypeExpr.concrete(MODEL_TYPE), label="model"),
                Input("image", _IMAGE, label="image"),
                Input(
                    "threshold",
                    TypeExpr.concrete(CORE_FLOAT),
                    label="threshold",
                    default=0.5,
                ),
                Input(
                    "class_name",
                    TypeExpr.concrete(CORE_COMBO),
                    default="all",
                    widget=ComboWidget(
                        options=tuple(ComboOption(name) for name in ("all", *_COCO_CLASSES))
                    ),
                    tooltip="Filter detections by class. Set to 'all' to disable filtering.",
                ),
                Input(
                    "max_detections",
                    TypeExpr.concrete(CORE_INT),
                    default=100,
                    tooltip=(
                        "Maximum number of detections to return per image. "
                        "In order of descending confidence score."
                    ),
                ),
                Output("regions", TypeExpr.concrete(REGION_TYPE)),
            ),
            occupies=("gpu",),
        )
        declared = with_identity_replacement(schema, "RTDETR_detect")
        rule = declared.replacements[0]
        return replace(
            declared,
            replacements=(
                replace(
                    rule,
                    source_body=tuple(
                        replace(row, id="bboxes") if isinstance(row, Output) else row
                        for row in schema.body
                    ),
                    cases=(replace(rule.cases[0], outputs=(("regions", "bboxes"),)),),
                ),
            ),
        )

    @classmethod
    def execute(
        cls, *, model: Any, image: Any, threshold: float, class_name: str, max_detections: int
    ) -> Mapping[str, object]:
        initialize_inference_process()
        management = importlib.import_module("dinkster_inference.model_management")
        utils = importlib.import_module("dinkster_inference.utils")
        image = materialize_image(image)
        batch_size, height, width, _ = image.shape
        management.load_model_gpu(model)
        results: list[dict[str, Any]] = []
        for index in range(0, batch_size, 32):
            batch = image[index : index + 32]
            image_in = utils.common_upscale(
                batch.movedim(-1, 1), 640, 640, "bilinear", crop="disabled"
            )
            results.extend(model.model.diffusion_model(image_in, (width, height)))
        frames: list[tuple[RegionItem, ...]] = []
        for detection in results:
            keep = detection["scores"] > threshold
            boxes = detection["boxes"][keep].cpu()
            labels = detection["labels"][keep].cpu()
            scores = detection["scores"][keep].cpu()
            frame = [
                RegionItem(
                    label=_COCO_CLASSES[int(label)],
                    score=float(score),
                    box=Region(
                        float(box[0]),
                        float(box[1]),
                        float(box[2] - box[0]),
                        float(box[3] - box[1]),
                    ),
                )
                for box, label, score in zip(boxes, labels, scores, strict=True)
                if class_name == "all" or _COCO_CLASSES[int(label)] == class_name
            ]
            frame.sort(
                key=lambda value: value.score if value.score is not None else 0, reverse=True
            )
            frames.append(tuple(frame[:max_detections]))
        return cls.outputs(regions=Regions(tuple(frames), (height, width)))


RTDETR_NODES = (RTDETR_detect,)
