"""Native RT-DETR detection and bounding-box visualization."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    BOX_TYPE,
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    DETECTION_TYPE,
    IMAGE_TYPE,
    MODEL_TYPE,
    REGION_TYPE,
    ComboOption,
    ComboWidget,
    Detection,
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
_IMAGE = TypeExpr.concrete(IMAGE_TYPE)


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
        )
        declared = with_identity_replacement(schema, "RTDETR_detect")
        rule = declared.replacements[0]
        return replace(
            declared,
            replacements=(
                replace(rule, cases=(replace(rule.cases[0], outputs=(("regions", "bboxes"),)),)),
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


class DrawBBoxes(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.rtdetr.draw_b_boxes",
            display_name="Draw BBoxes",
            category="image/detection",
            search_terms=(
                "bbox",
                "bounding box",
                "object detection",
                "rt_detr",
                "visualize detections",
                "coco",
            ),
            body=(
                Input("image", _IMAGE, required=False),
                Input(
                    "bboxes",
                    TypeExpr.list_of(TypeExpr.list_of(TypeExpr.union(BOX_TYPE, DETECTION_TYPE))),
                    pin_first=True,
                    default=[[{"x": 0, "y": 0, "width": 512, "height": 512}]],
                ),
                Output("out_image", _IMAGE),
            ),
        )
        return with_identity_replacement(schema, "DrawBBoxes")

    @classmethod
    def execute(cls, *, bboxes: Any, image: Any = None) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        transforms = importlib.import_module("torchvision.transforms")
        management = importlib.import_module("dinkster_inference.model_management")
        image = None if image is None else materialize_image(image)
        batch_size = image.shape[0] if image is not None else 1
        if not bboxes:
            bboxes = [[]]
        bboxes = [
            [
                {**box.region.to_record(), "label": box.label, "score": box.score}
                if isinstance(box, Detection)
                else box.to_record()
                for box in frame
            ]
            for frame in bboxes
        ]
        if len(bboxes) == 1:
            bboxes = bboxes * batch_size
        bboxes = (bboxes + [[]] * batch_size)[:batch_size]
        if image is None:
            batch_size = len(bboxes)
            width = max((int(d["x"] + d["width"]) for frame in bboxes for d in frame), default=640)
            height = max(
                (int(d["y"] + d["height"]) for frame in bboxes for d in frame), default=640
            )
            image = torch.zeros((batch_size, height, width, 3), dtype=torch.float32)
        outputs: list[Any] = []
        for index in range(batch_size):
            detections = bboxes[index]
            if detections:
                boxes = torch.tensor(
                    [
                        [d["x"], d["y"], d["x"] + d["width"], d["y"] + d["height"]]
                        for d in detections
                    ]
                )
                labels = [
                    d.get("label") if d.get("label") in _COCO_CLASSES else None for d in detections
                ]
                scores = torch.tensor([d.get("score", 1.0) for d in detections])
            else:
                boxes = torch.zeros((0, 4))
                labels = []
                scores = torch.zeros((0,))
            rendered = transforms.ToPILImage()(image[index].movedim(-1, 0))
            if detections:
                rendered = cls.draw_detections(rendered, boxes, labels, scores)
            outputs.append(transforms.ToTensor()(rendered).unsqueeze(0).movedim(1, -1))
        return cls.outputs(out_image=torch.cat(outputs, dim=0).to(management.intermediate_device()))

    @classmethod
    def draw_detections(cls, image: Any, boxes: Any, labels: Any, scores: Any) -> Any:
        image_draw = importlib.import_module("PIL.ImageDraw")
        image_font = importlib.import_module("PIL.ImageFont")
        draw = image_draw.Draw(image)
        try:
            font = image_font.truetype("arial.ttf", 16)
        except Exception:
            font = image_font.load_default()
        colors = (
            (255, 0, 0),
            (0, 200, 0),
            (0, 0, 255),
            (255, 165, 0),
            (128, 0, 128),
            (0, 255, 255),
            (255, 20, 147),
            (100, 149, 237),
        )
        for box, label, score in sorted(
            zip(boxes, labels, scores, strict=True), key=lambda entry: entry[2].item()
        ):
            x1, y1, x2, y2 = box.tolist()
            color = colors[(_COCO_CLASSES.index(label) if label is not None else 0) % len(colors)]
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            if label is not None:
                draw.text((x1 + 2, y1 + 2), f"{label} {score:.2f}", fill=color, font=font)
        return image


RTDETR_NODES = (RTDETR_detect, DrawBBoxes)
