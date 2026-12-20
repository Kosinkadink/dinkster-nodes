"""Grounded language-model detection with native regions and masks."""

from __future__ import annotations

import importlib
import json
import re
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CLIP_TYPE,
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    REGION_TYPE,
    BooleanWidget,
    ComboWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Region,
    RegionItem,
    Regions,
    StringWidget,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)

TASKS = (
    "segmentation",
    "detection",
    "referring",
    "point",
    "count_box",
    "count_point",
    "ocr",
    "ocr_grounding",
    "visual_prompt",
    "freeform",
)
_ITEM = re.compile(r"<(\d{1,4})>|<OBJ>")
_SHAPE = re.compile(
    r"<ref>(.*?)</ref>\s*<(box|point|polygon)>(.*?)(?:</(?:box|point|polygon)>|(?=<ref>)|$)",
    re.DOTALL,
)
_PROMPTS = {
    "segmentation": (
        "Locate the instances that match the following description and provide the alpha mattes: "
        "{phrase}"
    ),
    "detection": "Locate all the instances that match the following description: {labels}.",
    "referring": "Locate the instances that match the following description: {phrase}",
    "point": "point to: {labels}",
    "count_box": "How many {subject} in the image? Please count them with boxes.",
    "count_point": "How many {subject} in the image?",
    "ocr": "detect all the word in the box format",
    "ocr_grounding": "Locate the following text in the image: {text}",
}


def build_prompt(
    task: str, query: str, boxes: tuple[RegionItem, ...], width: int, height: int
) -> str:
    text = query.strip()
    if task == "visual_prompt":
        coords = ",".join(
            "".join(
                f"<{max(0, min(1000, int(v * 1000)))}>"
                for v in (
                    item.box.x / width,
                    item.box.y / height,
                    (item.box.x + item.box.width) / width,
                    (item.box.y + item.box.height) / height,
                )
            )
            for item in boxes
        )
        return (
            "Locate all similar objects in the image based on the reference boxes: "
            "<ref>object 1</ref><box>" + coords + "</box>"
        )
    if task == "freeform":
        return text
    labels = ". ".join(line.strip() for line in query.splitlines() if line.strip())
    phrase = text if not text or text[-1] in ".?!" else text + "."
    return _PROMPTS[task].format(text=text, labels=labels, phrase=phrase, subject=text or "objects")


def parse_shapes(
    text: str,
    width: int,
    height: int,
) -> tuple[list[RegionItem], list[dict[str, object]], dict[int, tuple[int, list[float]]]]:
    boxes: list[RegionItem] = []
    points: list[dict[str, object]] = []
    objects: dict[int, tuple[int, list[float]]] = {}
    object_positions = [match.start() for match in re.finditer("<OBJ>", text)]
    for match in _SHAPE.finditer(text):
        label = match[1].strip() or "object"
        for segment in re.finditer(r"[^,]+", match[3]):
            values: list[int] = []
            paired: dict[int, int] = {}
            for item in _ITEM.finditer(segment.group()):
                if item[1] is None:
                    paired[len(values) // 4 - 1] = object_positions.index(
                        match.start(3) + segment.start() + item.start()
                    )
                else:
                    values.append(int(item[1]))
            if match[2] == "point":
                for k in range(0, len(values) - 1, 2):
                    points.append(
                        {
                            "x": round(values[k] / 1000 * width),
                            "y": round(values[k + 1] / 1000 * height),
                            "label": label,
                        }
                    )
            elif match[2] == "box":
                for k in range(0, len(values) - 3, 4):
                    x1, y1, x2, y2 = (
                        values[k] / 1000 * width,
                        values[k + 1] / 1000 * height,
                        values[k + 2] / 1000 * width,
                        values[k + 3] / 1000 * height,
                    )
                    if x2 > x1 and y2 > y1:
                        if k // 4 in paired:
                            objects[len(boxes)] = (
                                paired[k // 4],
                                [v / 1000 for v in values[k : k + 4]],
                            )
                        boxes.append(RegionItem(label=label, box=Region(x1, y1, x2 - x1, y2 - y1)))
    return boxes, points, objects


class WeVisOneDetect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.llm.wevisone_detect",
            display_name="WeVisOne-VL Detect",
            category="image/detection",
            search_terms=("wevisone", "segment", "matting", "grounding", "pointing", "ocr"),
            body=(
                Input("clip", TypeExpr.concrete(CLIP_TYPE)),
                Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                Input(
                    "task",
                    TypeExpr.concrete(CORE_COMBO),
                    default="segmentation",
                    widget=ComboWidget(TASKS),
                ),
                Input(
                    "query",
                    TypeExpr.concrete(CORE_STRING),
                    default="",
                    widget=StringWidget(multiline=True),
                ),
                Input(
                    "regions",
                    TypeExpr.concrete(REGION_TYPE),
                    required=False,
                    tooltip="Reference boxes for visual prompting.",
                ),
                Input(
                    "individual_masks",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    default=False,
                    widget=BooleanWidget(label_on="on", label_off="off"),
                    tooltip="One mask per box instead of one union per frame.",
                ),
                Input(
                    "max_length",
                    TypeExpr.concrete(CORE_INT),
                    default=4096,
                    widget=NumberWidget(min=1, max=32768),
                ),
                Output("masks", TypeExpr.concrete(MASK_TYPE)),
                Output("regions", TypeExpr.concrete(REGION_TYPE)),
                Output(
                    "points",
                    TypeExpr.concrete(CORE_STRING),
                    tooltip="Points as JSON with pixel coordinates, labels and frame indices.",
                ),
                Output("text", TypeExpr.concrete(CORE_STRING)),
            ),
            occupies=("gpu",),
        )
        declared = with_identity_replacement(schema, "WeVisOneDetect")
        rule = declared.replacements[0]
        return replace(
            declared,
            replacements=(
                replace(
                    rule,
                    source_body=tuple(
                        replace(row, id="bboxes")
                        if isinstance(row, (Input, Output)) and row.id == "regions"
                        else row
                        for row in schema.body
                    ),
                    cases=(
                        replace(
                            rule.cases[0],
                            inputs=tuple(
                                (
                                    name,
                                    MappingSource.copy("bboxes") if name == "regions" else source,
                                )
                                for name, source in rule.cases[0].inputs
                            ),
                            outputs=tuple(
                                (a, "bboxes" if b == "regions" else b)
                                for a, b in rule.cases[0].outputs
                            ),
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        clip: Any,
        image: Any,
        task: str,
        query: str,
        individual_masks: bool = False,
        regions: Regions | None = None,
        max_length: int = 4096,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")
        management = importlib.import_module("dinkster_inference.model_management")
        ops = importlib.import_module("dinkster_inference.ops")
        image = materialize_image(image)
        batch, height, width, _ = image.shape
        frames = regions.frames if regions is not None else ()
        texts: list[str] = []
        all_masks: list[Any] = []
        all_boxes: list[tuple[RegionItem, ...]] = []
        all_points: list[dict[str, object]] = []
        for index in range(batch):
            frame = image[index : index + 1]
            references = (
                frames[0] if len(frames) == 1 else frames[index] if index < len(frames) else ()
            )
            tokens = clip.tokenize(
                build_prompt(task, query, references, width, height), image=frame
            )
            ids = clip.generate(
                tokens,
                do_sample=True,
                max_length=max_length,
                top_k=1,
                repetition_penalty=1.05,
                seed=0,
            )
            text = clip.decode(ids).strip()
            texts.append(text)
            boxes, points, objects = parse_shapes(text, width, height)
            all_boxes.append(tuple(boxes))
            all_points.extend({**point, "frame": index} for point in points)
            masks = torch.zeros(
                (len(boxes) if individual_masks or objects else 1, height, width),
                device=management.intermediate_device(),
            )
            if objects:
                device = clip.patcher.load_device
                with (
                    management.cuda_device_context(device),
                    ops.use_quantized_matmul(
                        clip.cond_stage_model,
                        device,
                    ),
                ):
                    logits = clip.cond_stage_model.decode_masks(
                        tokens,
                        ids,
                        frame,
                        device,
                        list(objects.values()),
                    )
                masks[list(objects)] = functional.interpolate(
                    logits.sigmoid()[None],
                    size=(height, width),
                    mode="bilinear",
                    align_corners=False,
                )[0].to(masks.device)
            if not individual_masks:
                masks = masks.amax(dim=0, keepdim=True)
            all_masks.append(masks)
        masks = torch.cat(all_masks)
        if len(masks) == 0:
            masks = torch.zeros((1, height, width), device=management.intermediate_device())
        return cls.outputs(
            masks=masks,
            regions=Regions(tuple(all_boxes), (height, width)),
            points=json.dumps(all_points),
            text="\n".join(texts),
        )
