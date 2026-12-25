"""Native SAM3 text, box and point detection with optional mask refinement."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    MODEL_TYPE,
    POINTS_TYPE,
    REGION_TYPE,
    BooleanWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Points,
    Region,
    RegionItem,
    Regions,
    ReplacementLink,
    ReplacementNode,
    StringWidget,
    TypeExpr,
    coerce_points,
    initialize_inference_process,
    materialize_image,
    materialize_latent,
    with_identity_replacement,
)

from .sam3 import extract_text_prompts


def _refine_mask(
    model: Any,
    image: Any,
    coarse: Any,
    box: Any,
    height: int,
    width: int,
    device: Any,
    dtype: Any,
    iterations: int,
) -> Any:
    torch = importlib.import_module("torch")
    functional = importlib.import_module("torch.nn.functional")
    utils = importlib.import_module("dinkster_inference.utils")

    def fallback() -> Any:
        return (
            functional.interpolate(
                coarse.unsqueeze(0).unsqueeze(0),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )[0]
            > 0
        ).float()

    if iterations <= 0:
        return fallback()
    x1, y1, x2, y2 = box.tolist()
    box_width, box_height = x2 - x1, y2 - y1
    cx1, cy1 = max(0, int(x1 - box_width * 0.1)), max(0, int(y1 - box_height * 0.1))
    cx2 = min(width, int(x2 + box_width * 0.1))
    cy2 = min(height, int(y2 + box_height * 0.1))
    if cx2 <= cx1 or cy2 <= cy1:
        return fallback()
    crop = image[cy1:cy2, cx1:cx2, :3]
    crop = utils.common_upscale(
        crop.unsqueeze(0).movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled"
    ).to(device=device, dtype=dtype)
    mask_height, mask_width = coarse.shape[-2:]
    mx1, my1 = int(cx1 / width * mask_width), int(cy1 / height * mask_height)
    mx2, my2 = int(cx2 / width * mask_width), int(cy2 / height * mask_height)
    if mx2 <= mx1 or my2 <= my1:
        return fallback()
    logits = coarse[..., my1:my2, mx1:mx2].unsqueeze(0).unsqueeze(0)
    for _ in range(iterations):
        refined_input = functional.interpolate(
            logits, size=(1008, 1008), mode="bilinear", align_corners=False
        )
        logits = model.forward_segment(crop, mask_inputs=refined_input)
    refined = functional.interpolate(
        logits, size=(cy2 - cy1, cx2 - cx1), mode="bilinear", align_corners=False
    )
    full = torch.zeros(1, 1, height, width, device=device, dtype=dtype)
    full[:, :, cy1:cy2, cx1:cx2] = refined
    coarse_full = functional.interpolate(
        coarse.unsqueeze(0).unsqueeze(0),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )
    return ((full[0] > 0) | (coarse_full[0] > 0)).float()


class SAM3_Detect(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.sam3.sam3_detect",
            display_name="SAM3 Detect",
            category="image/detection",
            search_terms=(
                "sam3",
                "segment anything",
                "open vocabulary",
                "text detection",
                "segment",
                "box",
                "bbox",
                "bounding box",
                "detection",
                "region",
                "segs",
            ),
            body=(
                Input("model", TypeExpr.concrete(MODEL_TYPE), label="model"),
                Input("image", TypeExpr.concrete(IMAGE_TYPE), label="image"),
                Input(
                    "conditioning",
                    TypeExpr.concrete(CONDITIONING_TYPE),
                    label="conditioning",
                    required=False,
                    tooltip="Text conditioning from CLIPTextEncode",
                ),
                Input(
                    "regions",
                    TypeExpr.concrete(REGION_TYPE),
                    label="regions",
                    required=False,
                    pin_first=True,
                    tooltip="Regions whose boxes prompt segmentation.",
                ),
                *(
                    Input(
                        name,
                        TypeExpr.concrete(POINTS_TYPE),
                        required=False,
                        pin_first=True,
                        tooltip=f"{label} points, scaled from their source frame size.",
                    )
                    for name, label in (
                        ("include", "Include"),
                        ("exclude", "Exclude"),
                    )
                ),
                Input(
                    "threshold",
                    TypeExpr.concrete(CORE_FLOAT),
                    label="threshold",
                    default=0.5,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                ),
                Input(
                    "refine_iterations",
                    TypeExpr.concrete(CORE_INT),
                    default=2,
                    widget=NumberWidget(min=0, max=5),
                    tooltip="SAM decoder refinement passes (0=use raw detector masks)",
                ),
                Input(
                    "individual_masks",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    default=False,
                    tooltip="Output per-object masks instead of union",
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Output("masks", TypeExpr.concrete(MASK_TYPE)),
                Output("regions", TypeExpr.concrete(REGION_TYPE)),
            ),
            occupies=("gpu",),
        )
        declared = with_identity_replacement(schema, "SAM3_Detect")
        rule = declared.replacements[0]
        case = rule.cases[0]
        return replace(
            declared,
            replacements=(
                replace(
                    rule,
                    source_body=tuple(
                        replace(row, id="bboxes")
                        if isinstance(row, (Input, Output)) and row.id == "regions"
                        else replace(
                            row,
                            id={"include": "positive_coords", "exclude": "negative_coords"}[row.id],
                            type=TypeExpr.concrete(CORE_STRING),
                            pin_first=False,
                            widget=StringWidget(multiline=False),
                        )
                        if isinstance(row, Input) and row.id in ("include", "exclude")
                        else row
                        for row in schema.body
                    ),
                    cases=(
                        replace(
                            case,
                            nodes=(
                                ("size", ReplacementNode("dinkster.image.info")),
                                ("include", ReplacementNode("dinkster.image.text_to_points")),
                                ("exclude", ReplacementNode("dinkster.image.text_to_points")),
                            ),
                            inputs=tuple(
                                (
                                    name,
                                    MappingSource.copy("bboxes") if name == "regions" else source,
                                )
                                for name, source in case.inputs
                                if name not in ("image", "include", "exclude")
                            )
                            + (
                                ("size:image", MappingSource.copy("image")),
                                ("include:text", MappingSource.copy("positive_coords")),
                                ("exclude:text", MappingSource.copy("negative_coords")),
                            ),
                            links=(
                                ReplacementLink("size:image", "image"),
                                ReplacementLink("size:width", "include:width"),
                                ReplacementLink("size:height", "include:height"),
                                ReplacementLink("size:width", "exclude:width"),
                                ReplacementLink("size:height", "exclude:height"),
                                ReplacementLink("include:points", "include"),
                                ReplacementLink("exclude:points", "exclude"),
                            ),
                            outputs=(("masks", "masks"), ("regions", "bboxes")),
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        image: Any,
        conditioning: Any = None,
        regions: Regions | None = None,
        include: Points | None = None,
        exclude: Points | None = None,
        threshold: float = 0.5,
        refine_iterations: int = 2,
        individual_masks: bool = False,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")
        management = importlib.import_module("dinkster_inference.model_management")
        utils = importlib.import_module("dinkster_inference.utils")
        image = materialize_image(image)
        batch, height, width, _ = image.shape
        image_in = utils.common_upscale(
            image[..., :3].movedim(-1, 1), 1008, 1008, "bilinear", crop="disabled"
        )

        def box_tensor(boxes: Any) -> Any:
            return torch.tensor(
                [
                    [
                        [
                            (box.x + box.width / 2) / width,
                            (box.y + box.height / 2) / height,
                            box.width / width,
                            box.height / height,
                        ]
                        for box in boxes
                    ]
                ],
                dtype=torch.float32,
            )

        per_frame_boxes: list[Any] | None = None
        if regions is not None and regions.frames:
            if len(regions.frames) not in (1, batch):
                raise ValueError("regions must have one frame or match the image count")
            per_frame_boxes = [
                box_tensor([area.box for area in areas]) if areas else None
                for areas in regions.frames
            ]
            while len(per_frame_boxes) < batch:
                per_frame_boxes.append(per_frame_boxes[-1])
        prompts_by_side = [
            coerce_points(value).scaled(width, height) if value is not None else None
            for value in (include, exclude)
        ]
        if any(
            value is not None and len(value.frames) not in (1, batch) for value in prompts_by_side
        ):
            raise ValueError("points must have one frame or match the image count")
        management.load_model_gpu(model)
        device = management.get_torch_device()
        dtype = model.model.get_dtype()
        sam = model.model.diffusion_model
        prompts = (
            extract_text_prompts(materialize_latent(conditioning), device, dtype)
            if conditioning is not None and len(conditioning) > 0
            else []
        )
        region_frames: list[tuple[RegionItem, ...]] = []
        all_masks: list[Any] = []
        progress = utils.ProgressBar(batch)
        for index in range(batch):
            frame = image_in[index : index + 1].to(device=device, dtype=dtype)
            positive, negative = (
                [point for point in value.frames[index % len(value.frames)] if point.visible]
                if value is not None
                else []
                for value in prompts_by_side
            )
            points = None
            if positive or negative:
                coordinates = [
                    [point.x / width * 1008, point.y / height * 1008]
                    for point in positive + negative
                ]
                points = {
                    "point_coords": torch.tensor([coordinates], dtype=dtype, device=device),
                    "point_labels": torch.tensor(
                        [[1] * len(positive) + [0] * len(negative)],
                        dtype=torch.int32,
                        device=device,
                    ),
                }
            boxes = None
            if per_frame_boxes is not None and per_frame_boxes[index] is not None:
                boxes = per_frame_boxes[index].to(device=device, dtype=dtype)
            frame_regions: list[RegionItem] = []
            frame_masks: list[Any] = []
            if points is not None:
                logits = sam.forward_segment(frame, point_inputs=points)
                for _ in range(max(0, refine_iterations - 1)):
                    logits = sam.forward_segment(frame, mask_inputs=logits)
                mask = functional.interpolate(
                    logits, size=(height, width), mode="bilinear", align_corners=False
                )
                pixels = (mask[0] > 0).float()
                frame_masks.append(pixels)
                frame_regions.extend(
                    RegionItem.from_mask(plane.detach().cpu().numpy()) for plane in pixels
                )
            if boxes is not None and not prompts:
                source_regions = regions.frames[index % len(regions.frames)] if regions else ()
                for box_index, box in enumerate(boxes[0]):
                    cx, cy, bw, bh = box.tolist()
                    corners = torch.tensor(
                        [
                            [
                                [(cx - bw / 2) * 1008, (cy - bh / 2) * 1008],
                                [(cx + bw / 2) * 1008, (cy + bh / 2) * 1008],
                            ]
                        ],
                        device=device,
                        dtype=dtype,
                    )
                    logits = sam.forward_segment(frame, box_inputs=corners)
                    for _ in range(max(0, refine_iterations - 1)):
                        logits = sam.forward_segment(frame, mask_inputs=logits)
                    mask = functional.interpolate(
                        logits, size=(height, width), mode="bilinear", align_corners=False
                    )
                    pixels = (mask[0] > 0).float()
                    frame_masks.append(pixels)
                    for plane in pixels:
                        segmented = RegionItem.from_mask(plane.detach().cpu().numpy())
                        frame_regions.append(
                            source_regions[box_index].with_changes(
                                box=segmented.box, mask=segmented.mask
                            )
                        )
            for embedding, text_mask, maximum in prompts:
                result = sam(
                    frame,
                    text_embeddings=embedding,
                    text_mask=text_mask,
                    boxes=boxes,
                    threshold=threshold,
                    orig_size=(height, width),
                )
                probabilities = result["scores"][0].sigmoid()
                keep = probabilities > threshold
                kept_boxes = result["boxes"][0][keep].cpu()
                kept_scores = probabilities[keep].cpu()
                kept_masks = result["masks"][0][keep]
                order = kept_scores.argsort(descending=True)[:maximum]
                kept_boxes, kept_scores, kept_masks = (
                    kept_boxes[order],
                    kept_scores[order],
                    kept_masks[order],
                )
                for box, score, mask in zip(kept_boxes, kept_scores, kept_masks, strict=True):
                    pixels = _refine_mask(
                        sam,
                        image[index],
                        mask,
                        box,
                        height,
                        width,
                        device,
                        dtype,
                        refine_iterations,
                    )
                    frame_masks.append(pixels)
                    frame_regions.append(
                        RegionItem(
                            label="object",
                            score=float(score),
                            box=Region(
                                float(box[0]),
                                float(box[1]),
                                float(box[2] - box[0]),
                                float(box[3] - box[1]),
                            ),
                            mask=pixels[0].detach().cpu().numpy(),
                        )
                    )
            region_frames.append(tuple(frame_regions))
            if frame_masks:
                combined = torch.cat(frame_masks, dim=0)
                all_masks.append(
                    combined if individual_masks else (combined > 0).any(dim=0).float()
                )
            else:
                shape = (0, height, width) if individual_masks else (height, width)
                all_masks.append(torch.zeros(*shape, device=management.intermediate_device()))
            progress.update(1)
        all_masks = [mask.to(management.intermediate_device()) for mask in all_masks]
        output = torch.cat(all_masks, dim=0) if individual_masks else torch.stack(all_masks)
        return cls.outputs(
            masks=output,
            regions=Regions(tuple(region_frames), (height, width)),
        )
