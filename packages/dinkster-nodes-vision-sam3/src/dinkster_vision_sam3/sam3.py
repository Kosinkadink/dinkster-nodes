"""Native SAM3 video tracking and packed-track mask selection."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CORE_FLOAT,
    CORE_INT,
    CORE_STRING,
    IMAGE_TYPE,
    MASK_TYPE,
    MODEL_TYPE,
    REGION_TYPE,
    SAM3_TRACK_DATA_TYPE,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    PackedRegionMask,
    RegionItem,
    Regions,
    StringWidget,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    materialize_latent,
    with_identity_replacement,
)


def extract_text_prompts(conditioning: Any, device: Any, dtype: Any) -> list[Any]:
    torch = importlib.import_module("torch")
    metadata = conditioning[0][1]
    multiple = metadata.get("sam3_multi_cond")
    prompts: list[Any] = []
    if multiple is not None:
        for entry in multiple:
            embedding = entry["cond"].to(device=device, dtype=dtype)
            mask = (
                entry["attention_mask"].to(device) if entry["attention_mask"] is not None else None
            )
            if mask is None:
                mask = torch.ones(
                    embedding.shape[0], embedding.shape[1], dtype=torch.int64, device=device
                )
            prompts.append((embedding, mask, entry.get("max_detections", 1)))
    else:
        embedding = conditioning[0][0].to(device=device, dtype=dtype)
        mask = metadata.get("attention_mask")
        if mask is not None:
            mask = mask.to(device)
        else:
            mask = torch.ones(
                embedding.shape[0], embedding.shape[1], dtype=torch.int64, device=device
            )
        prompts.append((embedding, mask, 1))
    return prompts


class SAM3_VideoTrack(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.sam3.sam3_video_track",
            display_name="Run SAM3 Video Track",
            category="image/detection",
            search_terms=(
                "sam3",
                "video",
                "track",
                "propagate",
                "box",
                "bbox",
                "bounding box",
                "detection",
                "region",
                "segs",
            ),
            body=(
                Input(
                    "images",
                    TypeExpr.concrete(IMAGE_TYPE),
                    label="images",
                    tooltip="Video frames as batched images",
                ),
                Input("model", TypeExpr.concrete(MODEL_TYPE), label="model"),
                Input(
                    "initial_mask",
                    TypeExpr.concrete(MASK_TYPE),
                    required=False,
                    tooltip="Mask(s) for the first frame to track (one per object)",
                ),
                Input(
                    "conditioning",
                    TypeExpr.concrete(CONDITIONING_TYPE),
                    label="conditioning",
                    required=False,
                    tooltip="Text conditioning for detecting new objects during tracking",
                ),
                Input(
                    "detection_threshold",
                    TypeExpr.concrete(CORE_FLOAT),
                    default=0.5,
                    widget=NumberWidget(min=0.0, max=1.0, step=0.01),
                    tooltip="Score threshold for text-prompted detection.",
                ),
                Input(
                    "max_objects",
                    TypeExpr.concrete(CORE_INT),
                    default=4,
                    widget=NumberWidget(min=0, max=64),
                    tooltip=(
                        "Max tracked objects. Initial masks count toward this limit. "
                        "0 uses the internal cap of 64."
                    ),
                ),
                Input(
                    "detect_interval",
                    TypeExpr.concrete(CORE_INT),
                    default=1,
                    widget=NumberWidget(min=1),
                    tooltip="Run detection every N frames (1=every frame). Higher values save "
                    "compute.",
                ),
                Output("regions", TypeExpr.concrete(REGION_TYPE)),
            ),
        )
        declared = with_identity_replacement(schema, "SAM3_VideoTrack")
        rule = declared.replacements[0]
        return replace(
            declared,
            replacements=(
                replace(
                    rule,
                    cases=(
                        replace(
                            rule.cases[0],
                            outputs=(("regions", "track_data"),),
                        ),
                    ),
                ),
            ),
        )

    @classmethod
    def execute(
        cls,
        *,
        images: Any,
        model: Any,
        initial_mask: Any = None,
        conditioning: Any = None,
        detection_threshold: float = 0.5,
        max_objects: int = 0,
        detect_interval: int = 1,
    ) -> Mapping[str, object]:
        initialize_inference_process()
        management = importlib.import_module("dinkster_inference.model_management")
        utils = importlib.import_module("dinkster_inference.utils")
        images = materialize_image(images)
        count, height, width, _ = images.shape
        management.load_model_gpu(model)
        device = management.get_torch_device()
        dtype = model.model.get_dtype()
        tracker = model.model.diffusion_model
        frames = images[..., :3].movedim(-1, 1)
        masks = None
        if initial_mask is not None:
            masks = materialize_image(initial_mask).unsqueeze(1).to(device=device, dtype=dtype)
        progress = utils.ProgressBar(count)
        text_prompts = None
        if conditioning is not None and len(conditioning) > 0:
            conditioning = materialize_latent(conditioning)
            text_prompts = [
                (embedding, mask)
                for embedding, mask, _ in extract_text_prompts(conditioning, device, dtype)
            ]
        elif initial_mask is None:
            raise ValueError("Either initial_mask or conditioning must be provided")
        result = tracker.forward_video(
            images=frames,
            initial_masks=masks,
            pbar=progress,
            text_prompts=text_prompts,
            new_det_thresh=detection_threshold,
            max_objects=max_objects,
            detect_interval=detect_interval,
            target_device=device,
            target_dtype=dtype,
        )
        packed = result["packed_masks"]
        region_frames: list[tuple[RegionItem, ...]] = []
        if packed is None:
            region_frames = [()] * count
        else:
            packed = packed.detach().cpu().numpy()
            scores = result["scores"]
            for frame in packed:
                areas = tuple(
                    RegionItem.from_mask(
                        PackedRegionMask(mask.tobytes(), mask.shape[0], mask.shape[1] * 8),
                        image_size=(height, width),
                        score=float(scores[index]) if index < len(scores) else None,
                        track_id=index,
                    )
                    for index, mask in enumerate(frame)
                )
                region_frames.append(areas)
        return cls.outputs(regions=Regions(tuple(region_frames), (height, width)))


class SAM3_TrackToMask(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.sam3.sam3_track_to_mask",
            display_name="SAM3 Track to Mask",
            category="image/detection",
            body=(
                Input("track_data", TypeExpr.concrete(SAM3_TRACK_DATA_TYPE)),
                Input(
                    "object_indices",
                    TypeExpr.concrete(CORE_STRING),
                    default="",
                    widget=StringWidget(multiline=False),
                    tooltip=(
                        "Comma-separated object indices to include (e.g. '0,2,3'). "
                        "Empty = all objects."
                    ),
                ),
                Output("masks", TypeExpr.concrete(MASK_TYPE), label="masks"),
            ),
        )
        return with_identity_replacement(schema, "SAM3_TrackToMask")

    @classmethod
    def execute(cls, *, track_data: Any, object_indices: str = "") -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        functional = importlib.import_module("torch.nn.functional")
        tracker = importlib.import_module("dinkster_inference.ldm.sam3.tracker")
        management = importlib.import_module("dinkster_inference.model_management")
        track_data = materialize_latent(track_data)
        packed = track_data["packed_masks"]
        height, width = track_data["orig_size"]
        if packed is None:
            return cls.outputs(
                masks=torch.zeros(
                    track_data["n_frames"], height, width, device=management.intermediate_device()
                )
            )
        count, objects = packed.shape[:2]
        if object_indices.strip():
            indices = [
                int(index.strip()) for index in object_indices.split(",") if index.strip().isdigit()
            ]
            indices = [index for index in indices if 0 <= index < objects]
        else:
            indices = list(range(objects))
        if not indices:
            return cls.outputs(
                masks=torch.zeros(count, height, width, device=management.intermediate_device())
            )
        union_packed = packed[:, indices[0]].clone()
        for index in indices[1:]:
            union_packed |= packed[:, index]
        union = tracker.unpack_masks(union_packed).unsqueeze(1).float()
        return cls.outputs(
            masks=functional.interpolate(
                union, size=(height, width), mode="bilinear", align_corners=False
            )[:, 0]
        )


SAM3_TRACKING_NODES = (SAM3_VideoTrack, SAM3_TrackToMask)
