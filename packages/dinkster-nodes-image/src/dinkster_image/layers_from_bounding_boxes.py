"""Place individual image frames using pixel boxes or normalized elements."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    ARRAY_TYPE,
    CORE_BOOLEAN,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    LAYERS_TYPE,
    MASK_TYPE,
    REGION_TYPE,
    BooleanWidget,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Record,
    Regions,
    ReplacementCase,
    ReplacementRule,
    SlotValue,
    TypeExpr,
    materialize_image,
)
from dinkster_pack_helpers.batch_resize import (
    batch_resize_section,
    composite_output_channels,
    match_batch_counts,
    match_image_channels,
    match_media_sizes,
)

from .bounding_boxes import boxes_from_input


def _integer(value: Any, default: int = 0) -> int:
    return (
        int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else default
    )


def _canvas(document: Any) -> tuple[int, int] | None:
    if not isinstance(document, dict):
        return None
    canvas: Any = cast("dict[str, Any]", document).get("canvas")
    if not isinstance(canvas, (list, tuple)) or len(cast("list[Any]", canvas)) != 2:
        return None
    width, height = (_integer(value) for value in cast("list[Any]", canvas))
    return (width, height) if width > 0 and height > 0 else None


def _boxes(value: Any, width: int, height: int) -> list[dict[str, Any]]:
    if isinstance(value, SlotValue):
        value = value.value
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"bboxes string input is not valid JSON: {error}") from error
    probe: list[Any] = cast("list[Any]", value) if isinstance(value, list) else [value]
    if probe and isinstance(probe[0], list):
        probe = cast("list[Any]", probe[0])
    has_elements = any(
        isinstance(box, dict) and isinstance(cast("dict[str, Any]", box).get("bbox"), (list, tuple))
        for box in probe
    )
    if has_elements and (width <= 0 or height <= 0):
        raise ValueError(
            "normalized element boxes need canvas_width and canvas_height to resolve to pixels"
        )
    return boxes_from_input(value, width, height)


class LayersFromBoundingBoxes(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.layers_from_bounding_boxes",
            display_name="Layers From Bounding Boxes",
            category="image",
            search_terms=(
                "LayersFromBoundingBoxes",
                "box",
                "bbox",
                "bounding box",
                "detection",
                "region",
                "segs",
            ),
            description=(
                "Turn images and regions into a layer stack, placing each region separately. "
                "Regions from one picture apply to every image; per-frame regions use their "
                "matching image. Normalized elements or JSON place one layer per image."
            ),
            body=(
                Input(
                    "image",
                    TypeExpr.concrete(IMAGE_TYPE),
                    tooltip="Image batch; each frame becomes one layer.",
                ),
                Input(
                    "bboxes",
                    TypeExpr.union(REGION_TYPE, ARRAY_TYPE, CORE_STRING),
                    label="regions",
                    tooltip=(
                        "Each region places a separate layer at its box and supplies its name. "
                        "Normalized elements (with a 'bbox') need canvas_width/canvas_height "
                        "to resolve to pixels. JSON accepts pixel boxes or normalized elements. "
                        "For elements or JSON, images without a matching box use the origin. "
                        "A box's width/height scales the layer to fit it. metadata.name (or desc) "
                        "and metadata.z_index are used when present, and metadata.content_rect "
                        "(frame-relative) crops the frame to its real content."
                    ),
                ),
                Input(
                    "mask",
                    TypeExpr.concrete(MASK_TYPE),
                    required=False,
                    tooltip=(
                        "Per-frame transparency, index-aligned with the image batch "
                        "(1 = transparent, LoadImage convention)."
                    ),
                ),
                Input(
                    "layers",
                    TypeExpr.concrete(LAYERS_TYPE),
                    required=False,
                    tooltip="Layer stack to append to. Leave unconnected to start a new stack.",
                ),
                Input(
                    "crop_to_content",
                    TypeExpr.concrete(CORE_BOOLEAN),
                    required=False,
                    default=True,
                    tooltip=(
                        "Crop each frame to metadata.content_rect where present and place the "
                        "content at the box position plus the rect offset. Leave on for batches "
                        "whose frames are padded - it keeps only the real content at its true spot."
                    ),
                    widget=BooleanWidget(label_on="on", label_off="off"),
                ),
                Input(
                    "canvas_width",
                    TypeExpr.concrete(CORE_INT),
                    required=False,
                    default=0,
                    widget=NumberWidget(min=0, max=16_384),
                    tooltip="Document canvas width. 0 derives it from the placed layers.",
                ),
                Input(
                    "canvas_height",
                    TypeExpr.concrete(CORE_INT),
                    required=False,
                    default=0,
                    widget=NumberWidget(min=0, max=16_384),
                    tooltip="Document canvas height. 0 derives it from the placed layers.",
                ),
                batch_resize_section(counts=True),
                Output(
                    "LAYERS",
                    TypeExpr.concrete(LAYERS_TYPE),
                    tooltip="The layer stack, ready for Create Layered Image.",
                ),
            ),
        )
        return replace(
            schema,
            replacements=(
                ReplacementRule(
                    from_type="LayersFromBoundingBoxes",
                    cases=(
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"if_sizes_differ": "stop"},
                            inputs={spec.id: MappingSource.copy(spec.id) for spec in schema.inputs},
                            outputs={spec.id: spec.id for spec in schema.outputs},
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        image: Any,
        bboxes: Any,
        mask: Any = None,
        layers: Any = None,
        crop_to_content: bool = True,
        canvas_width: int = 0,
        canvas_height: int = 0,
        if_sizes_differ: Record | None = None,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        original = materialize_image(image)
        image = match_image_channels([original], kind="alpha", node="Layers From Bounding Boxes")[0]
        source_count = len(image)
        if mask is not None:
            image, mask = match_batch_counts(
                [image, materialize_image(mask)], if_counts_differ, count=len(image)
            )
        image = composite_output_channels(image, original, original)
        if isinstance(bboxes, SlotValue):
            bboxes = bboxes.value
        placements: list[tuple[int, dict[str, Any]]] = []
        if isinstance(bboxes, Regions):
            if len(bboxes.frames) not in (0, 1, source_count):
                raise ValueError("regions must have one frame or match the image count")
            for index in range(image.shape[0]):
                for area in bboxes.frames[index % len(bboxes.frames)] if bboxes.frames else ():
                    placements.append(
                        (
                            index,
                            {
                                **area.box.to_record(),
                                "metadata": {"name": area.label},
                                "coverage": area.to_mask(image.shape[2], image.shape[1])
                                if area.mask is not None
                                else None,
                            },
                        )
                    )
        else:
            boxes = _boxes(bboxes, canvas_width, canvas_height)
            placements = [
                (index, boxes[index] if index < len(boxes) else {})
                for index in range(image.shape[0])
            ]
        previous = cast("dict[str, Any]", layers) if isinstance(layers, dict) else None
        items: list[dict[str, Any]] = list((previous.get("layers") or []) if previous else [])
        base_z = max((_integer(item.get("z_index")) for item in items), default=-1) + 1
        for position, (index, box) in enumerate(placements):
            meta = box.get("metadata")
            meta = cast("dict[str, Any]", meta) if isinstance(meta, dict) else {}
            frame = image[index : index + 1]
            frame_mask = None if mask is None else mask[index : index + 1]
            coverage = None
            if box.get("coverage") is not None:
                coverage = box["coverage"][None]
                if hasattr(image, "new_tensor"):
                    coverage = image.new_tensor(coverage)
            x, y = _integer(box.get("x")), _integer(box.get("y"))
            box_width, box_height = _integer(box.get("width")), _integer(box.get("height"))
            cropped = False
            rect = meta.get("content_rect")
            if (
                crop_to_content
                and isinstance(rect, (list, tuple))
                and len(cast("list[Any]", rect)) == 4
            ):
                left, top, width, height = (_integer(value) for value in cast("list[Any]", rect))
                left = min(max(left, 0), int(frame.shape[2]))
                top = min(max(top, 0), int(frame.shape[1]))
                width = min(max(width, 0), int(frame.shape[2]) - left)
                height = min(max(height, 0), int(frame.shape[1]) - top)
                if width > 0 and height > 0:
                    if frame_mask is not None:
                        mask_height, mask_width = frame_mask.shape[1:3]
                        if top >= mask_height or left >= mask_width:
                            policy = if_sizes_differ
                            if policy is not None and policy.key != "stop":
                                policy = Record("resize to the first", dict(policy))
                            frame_mask = match_media_sizes(
                                [frame_mask], policy, target_size=frame.shape[1:3]
                            )[0]
                    frame = frame[:, top : top + height, left : left + width]
                    if frame_mask is not None:
                        frame_mask = frame_mask[:, top : top + height, left : left + width]
                    if coverage is not None:
                        coverage = coverage[:, top : top + height, left : left + width]
                    x, y = x + left, y + top
                    cropped = True
            if frame_mask is not None:
                matched = match_media_sizes(
                    [frame, frame_mask, *([coverage] if coverage is not None else [])],
                    if_sizes_differ,
                )
                frame, frame_mask = matched[:2]
                if coverage is not None:
                    coverage = matched[2]
            if coverage is not None:
                frame_mask = 1 - coverage * (1 if frame_mask is None else 1 - frame_mask)
            item: dict[str, Any] = {
                "image": frame,
                "type": "raster",
                "x": x,
                "y": y,
                "z_index": _integer(meta.get("z_index"), base_z + position),
            }
            if not cropped:
                if box_width > 0:
                    item["w"] = box_width
                if box_height > 0:
                    item["h"] = box_height
            if frame_mask is not None:
                item["mask"] = frame_mask
            name = meta.get("name")
            if not (isinstance(name, str) and name):
                name = meta.get("desc")
            if isinstance(name, str) and name:
                item["name"] = name
            items.append(item)
        document: dict[str, Any] = {"version": 1, "layers": items}
        if canvas_width > 0 and canvas_height > 0:
            document["canvas"] = (canvas_width, canvas_height)
        elif inherited := _canvas(previous):
            document["canvas"] = inherited
        return {"LAYERS": document}
