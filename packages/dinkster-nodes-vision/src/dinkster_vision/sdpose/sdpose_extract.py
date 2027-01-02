"""SDPose feature capture and OpenPose frame conversion."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

from dinkster_api.v1 import (
    CORE_INT,
    IMAGE_TYPE,
    MODEL_TYPE,
    POSE_TYPE,
    REGION_TYPE,
    VAE_TYPE,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Regions,
    TypeExpr,
    initialize_inference_process,
    materialize_image,
    with_identity_replacement,
)
from dinkster_pack_helpers.lotus_embedding import lotus_conditioning
from dinkster_pack_helpers.pose import (
    BODY_EDGES,
    FOOT_EDGES,
    HAND_EDGES,
    Pose,
    PoseKeypoint,
    PoseSkeleton,
)

# Engine reads this literal before importing the pack.
SAMPLING_API = "primitives/1"


def _openpose_frames(
    keypoints: list[Any], scores: list[Any], height: int, width: int
) -> list[Pose]:
    np = importlib.import_module("numpy")

    def points(kp: Any, sc: Any) -> tuple[PoseKeypoint | None, ...]:
        # SDPose returns heatmap peaks, which can exceed the confidence range.
        return tuple(
            PoseKeypoint(float(x), float(y), min(float(score), 1.0)) if score > 0 else None
            for (x, y), score in zip(kp, sc, strict=True)
        )

    frames: list[Pose] = []
    for frame_kp, frame_sc in zip(keypoints, scores, strict=False):
        skeletons: list[PoseSkeleton] = []
        for subject, (raw_kp, raw_sc) in enumerate(zip(frame_kp, frame_sc, strict=False)):
            kp, sc = np.array(raw_kp, dtype=np.float32), np.array(raw_sc, dtype=np.float32)
            if len(kp) >= 17:
                neck = (kp[5] + kp[6]) / 2
                neck_score = min(sc[5], sc[6]) if sc[5] > 0.3 and sc[6] > 0.3 else 0
                kp, sc = np.insert(kp, 17, neck, axis=0), np.insert(sc, 17, neck_score)
                source = np.array([17, 6, 8, 10, 7, 9, 12, 14, 16, 13, 15, 2, 1, 4, 3])
                target = np.array([1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17])
                copied_kp, copied_sc = kp.copy(), sc.copy()
                copied_kp[target], copied_sc[target] = kp[source], sc[source]
                kp, sc = copied_kp, copied_sc
            face = np.concatenate([kp[24:92], kp[[14, 15]]], axis=0)
            face_scores = np.concatenate([sc[24:92], sc[[14, 15]]], axis=0)
            for kind, layout, values, confidence, edges in (
                ("person", "openpose_body_feet", kp[:24], sc[:24], BODY_EDGES + FOOT_EDGES),
                ("face", "openpose_face", face, face_scores, ()),
                ("right_hand", "openpose_hand", kp[92:113], sc[92:113], HAND_EDGES),
                ("left_hand", "openpose_hand", kp[113:134], sc[113:134], HAND_EDGES),
            ):
                skeletons.append(
                    PoseSkeleton(kind, layout, subject, False, points(values, confidence), edges)
                )
        frames.append(Pose(width, height, tuple(skeletons)))
    return frames


class SDPoseKeypointExtractor(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.vision.sdpose.sd_pose_keypoint_extractor",
            display_name="SDPose Keypoint Extractor",
            category="image/detection",
            search_terms=(
                "openpose",
                "pose detection",
                "preprocessor",
                "keypoints",
                "sdpose",
                "box",
                "bbox",
                "bounding box",
                "detection",
                "region",
                "segs",
            ),
            description=(
                "Extract pose keypoints from images using the SDPose model: "
                "https://huggingface.co/Comfy-Org/SDPose/tree/main/checkpoints"
            ),
            body=(
                Input("model", TypeExpr.concrete(MODEL_TYPE)),
                Input("vae", TypeExpr.concrete(VAE_TYPE)),
                Input("image", TypeExpr.concrete(IMAGE_TYPE)),
                Input(
                    "batch_size",
                    TypeExpr.concrete(CORE_INT),
                    default=16,
                    widget=NumberWidget(min=1, max=10000, step=1),
                ),
                Input(
                    "bboxes",
                    TypeExpr.concrete(REGION_TYPE),
                    label="regions",
                    required=False,
                    pin_first=True,
                    tooltip="Optional regions for more accurate detections. "
                    "Required for multi-person detection.",
                ),
                Output(
                    "keypoints",
                    TypeExpr.list_of(TypeExpr.concrete(POSE_TYPE)),
                    label="pose",
                    tooltip="Body, feet, face and hand skeletons in the source image coordinates.",
                ),
            ),
            occupies=("gpu",),
        )
        return with_identity_replacement(schema, "SDPoseKeypointExtractor")

    @classmethod
    def execute(
        cls, *, model: Any, vae: Any, image: Any, batch_size: int, bboxes: Regions | None = None
    ) -> Mapping[str, object]:
        initialize_inference_process()
        torch = importlib.import_module("torch")
        np = importlib.import_module("numpy")
        utils = importlib.import_module("dinkster_inference.utils")
        sample = importlib.import_module("dinkster_inference.sample")
        samplers = importlib.import_module("dinkster_inference.samplers")
        image = materialize_image(image)
        height, width = image.shape[-3:-1]
        context = lotus_conditioning()
        captured = None

        def output_patch(h: Any, hsp: Any, transformer_options: Any) -> tuple[Any, Any]:
            nonlocal captured
            if h.shape[1] == 640:
                captured = h.clone()
            return h, hsp

        clone = model.clone()
        clone.model_options["transformer_options"] = {
            "patches": {"output_block_patch": [output_patch]}
        }
        if not hasattr(model.model.diffusion_model, "heatmap_head"):
            raise ValueError(
                "The provided model does not have a heatmap_head. "
                "Please use SDPose model from here "
                "https://huggingface.co/Comfy-Org/SDPose/tree/main/checkpoints."
            )
        head = model.model.diffusion_model.heatmap_head
        model_w, model_h = int(head.heatmap_size[0]) * 4, int(head.heatmap_size[1]) * 4

        def resize(images: Any) -> tuple[Any, float, float]:
            h, w = images.shape[-3:-1]
            method = "area" if model_h <= h and model_w <= w else "bilinear"
            scaled = utils.common_upscale(
                images.permute(0, 3, 1, 2).float(), model_w, model_h, method, crop="disabled"
            )
            return scaled.permute(0, 2, 3, 1), model_w / w, model_h / h

        def remap(kp: Any, sx: float, sy: float, x: int = 0, y: int = 0) -> Any:
            kp = kp.copy() if isinstance(kp, np.ndarray) else np.array(kp, dtype=np.float32)
            invalid = kp[..., 0] < 0
            kp[..., 0], kp[..., 1] = kp[..., 0] / sx + x, kp[..., 1] / sy + y
            kp[invalid] = -1
            return kp

        def run(latent: Any) -> Any:
            nonlocal captured
            captured = None
            sigmas = samplers.calculate_sigmas(
                clone.get_model_object("model_sampling"), "simple", 1
            )
            sample.sample_custom(
                clone,
                noise=torch.zeros_like(latent),
                cfg=1.0,
                sampler=samplers.sampler_object("euler"),
                sigmas=sigmas.to(clone.load_device),
                positive=context,
                negative=context,
                latent_image=latent,
                disable_pbar=True,
            )
            return head(captured)

        keypoints: list[Any] = []
        scores: list[Any] = []
        total = image.shape[0]
        progress = utils.ProgressBar(total)
        if bboxes is None:
            for start in range(0, total, batch_size):
                resized, sx, sy = resize(image[start : start + batch_size])
                kp_batch, sc_batch = run(vae.encode(resized))
                for kp, sc in zip(kp_batch, sc_batch, strict=False):
                    keypoints.append([remap(kp, sx, sy)])
                    scores.append([sc])
                progress.update(len(kp_batch))
        else:
            region_frames = bboxes.frames
            if len(region_frames) not in (0, 1, total):
                raise ValueError("regions must have one frame or match the image count")
            for index in range(total):
                img = image[index : index + 1]
                areas = region_frames[index % len(region_frames)] if region_frames else ()
                frame_kp: list[Any] = []
                frame_sc: list[Any] = []
                if areas:
                    for area in areas:
                        box = area.box
                        x1, y1 = max(0, int(box.x)), max(0, int(box.y))
                        x2 = min(width, int(box.right))
                        y2 = min(height, int(box.bottom))
                        if x2 <= x1 or y2 <= y1:
                            continue
                        resized, sx, sy = resize(img[:, y1:y2, x1:x2, :])
                        kp, sc = run(vae.encode(resized))
                        frame_kp.append(remap(kp[0], sx, sy, x1, y1))
                        frame_sc.append(sc[0])
                keypoints.append(frame_kp)
                scores.append(frame_sc)
                progress.update(1)
        return cls.outputs(keypoints=_openpose_frames(keypoints, scores, height, width))
