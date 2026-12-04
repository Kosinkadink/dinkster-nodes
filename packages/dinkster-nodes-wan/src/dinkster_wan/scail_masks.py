"""SCAIL identity colors from regions or a plain reference mask."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    CORE_COMBO,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    REGION_TYPE,
    ComboWidget,
    Input,
    Node,
    NodeSchema,
    Output,
    RegionItem,
    Regions,
    StringWidget,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)

_PALETTE = (
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (1.0, 0.0, 1.0),
    (0.0, 1.0, 1.0),
    (1.0, 1.0, 0.0),
)
_SORT_OPTIONS = ("none", "left_to_right", "area")
type Identity = tuple[str, int | str]


def _identity(item: RegionItem, position: int) -> Identity:
    return ("track", item.track_id) if item.track_id is not None else ("index", position)


def _size(regions: Regions) -> tuple[int, int]:
    if regions.image_size is not None:
        return regions.image_size
    return (
        max(
            1,
            math.ceil(
                max((item.box.bottom for frame in regions.frames for item in frame), default=1)
            ),
        ),
        max(
            1,
            math.ceil(
                max((item.box.right for frame in regions.frames for item in frame), default=1)
            ),
        ),
    )


def _render_regions(
    regions: Regions,
    background: float,
    sort_by: str,
    object_indices: str,
    torch: Any,
    management: Any,
) -> Any:
    height, width = _size(regions)
    frames = regions.frames or ((),)
    first: dict[Identity, tuple[int, float, float]] = {}
    for index, frame in enumerate(frames):
        for position, item in enumerate(frame):
            identity = _identity(item, position)
            if identity in first and first[identity][0] < len(frames):
                continue
            mask = torch.from_numpy(item.to_mask(width, height)) > 0.5
            if mask.any():
                ys, xs = torch.where(mask)
                first[identity] = (index, float(xs.float().mean()) / width, float(len(ys)))
            else:
                first.setdefault(identity, (len(frames), 0.0, 0.0))
    order = list(first)
    if sort_by == "left_to_right":
        order.sort(key=lambda key: first[key][:2])
    elif sort_by == "area":
        order.sort(key=lambda key: (first[key][0], -first[key][2]))
    elif sort_by != "none":
        raise ValueError(f"unknown SCAIL region order: {sort_by}")
    if object_indices.strip():
        indices = [
            int(part.strip()) for part in object_indices.split(",") if part.strip().isdigit()
        ]
        order = [order[index] for index in indices if index < len(order)]
    output = torch.full(
        (len(frames), height, width, 3),
        background,
        device=management.intermediate_device(),
        dtype=management.intermediate_dtype(),
    )
    for index, frame in enumerate(frames):
        by_id = {_identity(item, position): item for position, item in enumerate(frame)}
        covered = torch.zeros((height, width), dtype=torch.bool, device=output.device)
        for color_index, identity in enumerate(order):
            item = by_id.get(identity)
            if item is None:
                continue
            mask = torch.from_numpy(item.to_mask(width, height)).to(output.device) > 0.5
            output[index][mask & ~covered] = output.new_tensor(
                _PALETTE[color_index % len(_PALETTE)]
            )
            covered |= mask
    return output


def _render_mask(mask: Any, background: float, torch: Any, management: Any) -> Any:
    if mask.ndim == 2:
        mask = mask.unsqueeze(0)
    mask = mask.to(device=management.intermediate_device(), dtype=management.intermediate_dtype())
    output = torch.full((*mask.shape, 3), background, device=mask.device, dtype=mask.dtype)
    output[mask > 0.5] = output.new_tensor(_PALETTE[0])
    return output


class SCAIL2ColoredMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.wan.scail2_colored_mask",
            display_name="Create SCAIL-2 Colored Mask",
            category="model/conditioning/wan/scail",
            search_terms=("box", "bbox", "bounding box", "detection", "region", "segs"),
            body=(
                Input("driving_track_data", TypeExpr.concrete(REGION_TYPE), label="regions"),
                Input(
                    "ref_track_data",
                    TypeExpr.union(REGION_TYPE, MASK_TYPE),
                    required=False,
                    label="reference masks",
                    tooltip="Reference regions, or a plain mask rendered as one identity.",
                ),
                Input(
                    "object_indices",
                    TypeExpr.concrete(CORE_STRING),
                    default="",
                    widget=StringWidget(multiline=False),
                ),
                Input(
                    "sort_by",
                    TypeExpr.concrete(CORE_COMBO),
                    default="left_to_right",
                    widget=ComboWidget(options=_SORT_OPTIONS),
                ),
                Input("replacement_mode", TypeExpr.concrete(CORE_BOOLEAN), default=False),
                Output("pose_video_mask", TypeExpr.concrete(IMAGE_TYPE)),
                Output("reference_image_mask", TypeExpr.concrete(IMAGE_TYPE)),
            ),
        )
        return with_identity_replacement(schema, "SCAIL2ColoredMask")

    @classmethod
    def execute(
        cls,
        *,
        driving_track_data: Regions,
        object_indices: str,
        sort_by: str,
        replacement_mode: bool,
        ref_track_data: object = None,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        management = importlib.import_module("dinkster_inference.model_management")
        pose_background = 1.0 if replacement_mode else 0.0
        reference_background = 1.0 - pose_background
        pose = _render_regions(
            driving_track_data, pose_background, sort_by, object_indices, torch, management
        )
        if isinstance(ref_track_data, Regions):
            reference = _render_regions(
                ref_track_data, reference_background, sort_by, object_indices, torch, management
            )
        elif ref_track_data is not None:
            reference = _render_mask(
                materialize_image(ref_track_data), reference_background, torch, management
            )
        else:
            height, width = _size(driving_track_data)
            reference = torch.full(
                (1, height, width, 3),
                reference_background,
                device=management.intermediate_device(),
                dtype=management.intermediate_dtype(),
            )
        return cls.outputs(pose_video_mask=pose, reference_image_mask=reference)
