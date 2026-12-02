"""Native ComfyUI batching and color-transfer nodes."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    IMAGE_TYPE,
    MASK_TYPE,
    Choice,
    ComboOption,
    ComboWidget,
    Group,
    Input,
    Item,
    Members,
    Node,
    NodeSchema,
    Numbered,
    NumberWidget,
    Option,
    Output,
    Record,
    TypeExpr,
    materialize_image,
    report_progress,
    with_identity_replacement,
)

_IMAGE = TypeExpr.concrete(IMAGE_TYPE)
_MASK = TypeExpr.concrete(MASK_TYPE)
_INT = TypeExpr.concrete(CORE_INT)
_FLOAT = TypeExpr.concrete(CORE_FLOAT)
_COMBO = TypeExpr.concrete(CORE_COMBO)


def _number(
    name: str,
    value_type: TypeExpr,
    default: float | int,
    minimum: float | int,
    maximum: float | int,
    step: float | int | None = None,
    *,
    doc: str = "",
) -> Input:
    return Input(
        name,
        value_type,
        default=default,
        tooltip=doc,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


def _combo(
    name: str, options: tuple[str, ...], default: str | None = None, *, doc: str = ""
) -> Input:
    return Input(
        name,
        _COMBO,
        default=default,
        tooltip=doc,
        widget=ComboWidget(tuple(ComboOption(option) for option in options)),
    )


def _image_or_mask(value: Any) -> Any:
    return materialize_image(value)


def _common_upscale(value: Any, width: int, height: int, method: str, crop: str) -> Any:
    return importlib.import_module("dinkster_inference.utils").common_upscale(
        value, width, height, method, crop
    )


def _batch_images(images: list[Any]) -> Any | None:
    if not images:
        return None
    torch = importlib.import_module("torch")
    images = [materialize_image(image) for image in images]
    channels = max(image.shape[-1] for image in images)
    padded = [
        torch.nn.functional.pad(image, (0, 1), mode="constant", value=1.0)
        if image.shape[-1] < channels
        else image
        for image in images
    ]
    first = padded[0]
    resized = [
        _common_upscale(
            image.movedim(-1, 1), first.shape[2], first.shape[1], "bilinear", "center"
        ).movedim(1, -1)
        if image.shape[1:] != first.shape[1:]
        else image
        for image in padded
    ]
    return torch.cat(resized, dim=0)


def _batch_masks(masks: list[Any]) -> Any | None:
    if not masks:
        return None
    torch = importlib.import_module("torch")
    masks = [_image_or_mask(mask) for mask in masks]
    first = masks[0]
    resized = [
        _common_upscale(
            mask.unsqueeze(1), first.shape[2], first.shape[1], "bilinear", "center"
        ).squeeze(1)
        if mask.shape[1:] != first.shape[1:]
        else mask
        for mask in masks
    ]
    return torch.cat(resized, dim=0)


class BatchImagesNode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.batch_images",
            display_name="Batch Images",
            category="image/batch",
            body=(
                Group(
                    "images",
                    value=Input("image", _IMAGE),
                    min_members=1,
                    max_members=50,
                    optional_after_minimum=True,
                    keys=Numbered("image", start=0),
                ),
                Output("IMAGE", _IMAGE),
            ),
        )
        return with_identity_replacement(schema, "BatchImagesNode")

    @classmethod
    def execute(cls, *, images: Members[Item]) -> Mapping[str, object]:
        return cls.outputs(IMAGE=_batch_images([member.value for member in images]))


class BatchMasksNode(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.batch_masks",
            display_name="Batch Masks",
            category="image/mask",
            body=(
                Group(
                    "masks",
                    value=Input("mask", _MASK),
                    min_members=1,
                    max_members=50,
                    optional_after_minimum=True,
                    keys=Numbered("mask", start=0),
                ),
                Output("MASK", _MASK),
            ),
        )
        return with_identity_replacement(schema, "BatchMasksNode")

    @classmethod
    def execute(cls, *, masks: Members[Item]) -> Mapping[str, object]:
        return cls.outputs(MASK=_batch_masks([member.value for member in masks]))


class ColorTransfer(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.image.color_transfer",
            display_name="Transfer Color",
            description="Match the colors of one image to another using various algorithms.",
            category="image/filters",
            body=(
                Input("image_target", _IMAGE, tooltip="Image(s) to apply the color transform to."),
                Input("image_ref", _IMAGE, tooltip="Reference image(s) to match colors to."),
                _combo("method", ("reinhard_lab", "mkl_lab", "histogram"), "reinhard_lab"),
                Choice(
                    "source_stats",
                    options=(
                        Option("per_frame"),
                        Option("uniform"),
                        Option("target_frame", rows=(_number("target_index", _INT, 0, 0, 10000),)),
                    ),
                    tooltip=(
                        "per_frame: each frame matched to image_ref individually. uniform: pool "
                        "stats across all source frames as baseline, match to image_ref. "
                        "target_frame: use one chosen frame as the source baseline for the "
                        "transform to image_ref, applied uniformly to all frames (preserves "
                        "relative differences)"
                    ),
                ),
                _number("strength", _FLOAT, 1.0, 0.0, 10.0, 0.01),
                Output("image", _IMAGE),
            ),
        )
        return with_identity_replacement(schema, "ColorTransfer")

    @staticmethod
    def _to_lab(images: Any, index: int, device: Any) -> Any:
        torch = importlib.import_module("torch")
        color = importlib.import_module("kornia.color")
        return color.rgb_to_lab(
            images[index : index + 1].to(device, dtype=torch.float32).permute(0, 3, 1, 2)
        )

    @classmethod
    def _pool_stats(
        cls, images: Any, device: Any, reinhard: bool, epsilon: float
    ) -> tuple[Any, Any]:
        torch = importlib.import_module("torch")
        frames, channels = images.shape[0], images.shape[3]
        pixels = images.shape[1] * images.shape[2]
        mean = torch.zeros(channels, 1, device=device, dtype=torch.float32)
        for index in range(frames):
            mean += cls._to_lab(images, index, device).view(channels, -1).mean(dim=-1, keepdim=True)
        mean /= frames
        accumulator = torch.zeros(
            channels, 1 if reinhard else channels, device=device, dtype=torch.float32
        )
        for index in range(frames):
            centered = cls._to_lab(images, index, device).view(channels, -1) - mean
            accumulator += (
                (centered * centered).mean(dim=-1, keepdim=True)
                if reinhard
                else centered @ centered.T / pixels
            )
        return (
            (mean, torch.sqrt(accumulator / frames).clamp_min_(epsilon))
            if reinhard
            else (mean, accumulator / frames)
        )

    @staticmethod
    def _frame_stats(lab: Any, pixels: int, reinhard: bool, epsilon: float) -> tuple[Any, Any]:
        mean = lab.mean(dim=-1, keepdim=True)
        if reinhard:
            return mean, lab.std(dim=-1, keepdim=True, unbiased=False).clamp_min_(epsilon)
        centered = lab - mean
        return mean, centered @ centered.T / pixels

    @staticmethod
    def _mkl_matrix(source: Any, reference: Any, epsilon: float) -> Any:
        torch = importlib.import_module("torch")
        source_values, source_vectors = torch.linalg.eigh(source)
        source_root = torch.sqrt(source_values.clamp_min(0)).clamp_min_(epsilon)
        scaled_vectors = source_vectors * source_root.unsqueeze(0)
        middle_values, middle_vectors = torch.linalg.eigh(
            scaled_vectors.T @ reference @ scaled_vectors
        )
        middle_root = torch.sqrt(middle_values.clamp_min(0))
        inverse_scaled = source_vectors * (1.0 / source_root).unsqueeze(0)
        return (
            inverse_scaled
            @ ((middle_vectors * middle_root.unsqueeze(0)) @ middle_vectors.T)
            @ inverse_scaled.T
        )

    @staticmethod
    def _histogram_lut(source: Any, reference: Any, bins: int = 256) -> Any:
        torch = importlib.import_module("torch")
        source_bins = (source * (bins - 1)).long().clamp(0, bins - 1)
        reference_bins = (reference * (bins - 1)).long().clamp(0, bins - 1)
        source_histogram = torch.zeros(
            source.shape[0], bins, device=source.device, dtype=source.dtype
        )
        reference_histogram = torch.zeros(
            reference.shape[0], bins, device=reference.device, dtype=reference.dtype
        )
        source_histogram.scatter_add_(1, source_bins, torch.ones_like(source))
        reference_histogram.scatter_add_(1, reference_bins, torch.ones_like(reference))
        source_cdf = source_histogram.cumsum(1)
        reference_cdf = reference_histogram.cumsum(1)
        return torch.searchsorted(
            reference_cdf / reference_cdf[:, -1:], source_cdf / source_cdf[:, -1:]
        ).clamp_max_(bins - 1).float() / (bins - 1)

    @classmethod
    def _pooled_cdf(cls, images: Any, device: Any, bins: int = 256) -> Any:
        torch = importlib.import_module("torch")
        histogram = torch.zeros(images.shape[3], bins, device=device, dtype=torch.float32)
        for index in range(images.shape[0]):
            frame = (
                images[index]
                .to(device, dtype=torch.float32)
                .permute(2, 0, 1)
                .reshape(images.shape[3], -1)
            )
            histogram.scatter_add_(
                1, (frame * (bins - 1)).long().clamp(0, bins - 1), torch.ones_like(frame)
            )
        cdf = histogram.cumsum(1)
        return cdf / cdf[:, -1:]

    @classmethod
    def _histogram_transform(
        cls, target: Any, reference: Any, device: Any, stats: str, target_index: int
    ) -> Any | None:
        if stats == "per_frame":
            return None
        reference_cdf = cls._pooled_cdf(reference, device)
        index = min(target_index, target.shape[0] - 1)
        source = target[index : index + 1] if stats == "target_frame" else target
        return (
            importlib.import_module("torch")
            .searchsorted(reference_cdf, cls._pooled_cdf(source, device))
            .clamp_max_(255)
            .float()
            / 255.0
        )

    @classmethod
    def _lab_transform(
        cls, target: Any, reference: Any, device: Any, stats: str, target_index: int, reinhard: bool
    ) -> Callable[[Any, int], Any]:
        epsilon = 1e-6
        frames, height, width, channels = target.shape
        reference_frames = reference.shape[0]
        pixels, reference_pixels = height * width, reference.shape[1] * reference.shape[2]
        reference_mean: Any = None
        reference_scale: Any = None
        if reference_frames == 1 or stats in ("uniform", "target_frame"):
            reference_mean, reference_scale = cls._pool_stats(reference, device, reinhard, epsilon)
        if stats in ("uniform", "target_frame"):
            if stats == "target_frame":
                source_lab = cls._to_lab(target, min(target_index, frames - 1), device).view(
                    channels, -1
                )
                source_mean, source_scale = cls._frame_stats(source_lab, pixels, reinhard, epsilon)
            else:
                source_mean, source_scale = cls._pool_stats(target, device, reinhard, epsilon)
            if reinhard:
                scale, offset = (
                    reference_scale / source_scale,
                    reference_mean - reference_scale / source_scale * source_mean,
                )
                return lambda source, _: source * scale + offset
            transform = cls._mkl_matrix(source_scale, reference_scale, epsilon)
            offset = reference_mean - transform @ source_mean
            return lambda source, _: transform @ source + offset

        def per_frame(source: Any, index: int) -> Any:
            source_mean, source_scale = cls._frame_stats(source, pixels, reinhard, epsilon)
            if reference_frames == 1:
                ref_mean, ref_scale = reference_mean, reference_scale
            else:
                ref_lab = cls._to_lab(reference, min(index, reference_frames - 1), device).view(
                    channels, -1
                )
                ref_mean, ref_scale = cls._frame_stats(ref_lab, reference_pixels, reinhard, epsilon)
            centered = source - source_mean
            if reinhard:
                return centered * (ref_scale / source_scale) + ref_mean
            return (
                cls._mkl_matrix(centered @ centered.T / pixels, ref_scale, epsilon) @ centered
                + ref_mean
            )

        return per_frame

    @classmethod
    def execute(
        cls,
        *,
        image_target: Any,
        image_ref: Any,
        method: str,
        source_stats: Record,
        strength: float = 1.0,
    ) -> Mapping[str, object]:
        target = materialize_image(image_target)
        if strength == 0 or image_ref is None:
            return cls.outputs(image=target)
        torch = importlib.import_module("torch")
        color = importlib.import_module("kornia.color")
        reference = materialize_image(image_ref)
        management = importlib.import_module("dinkster_inference.model_management")
        device, output_device, output_dtype = (
            management.get_torch_device(),
            management.intermediate_device(),
            management.intermediate_dtype(),
        )
        frames, height, width, channels = target.shape
        output = torch.empty(
            frames, height, width, channels, device=output_device, dtype=output_dtype
        )
        stats, target_index = source_stats.key, cast("int", source_stats.get("target_index", 0))
        if method == "histogram":
            uniform = cls._histogram_transform(target, reference, device, stats, target_index)
            for index in range(frames):
                source = target[index].to(device, dtype=torch.float32).permute(2, 0, 1)
                flat = source.reshape(channels, -1)
                lut = uniform
                if lut is None:
                    ref = (
                        reference[min(index, reference.shape[0] - 1)]
                        .to(device, dtype=torch.float32)
                        .permute(2, 0, 1)
                        .reshape(channels, -1)
                    )
                    lut = cls._histogram_lut(flat, ref)
                matched = lut.gather(1, (flat * 255).long().clamp(0, 255)).view(
                    channels, height, width
                )
                output[index] = (
                    (matched if strength == 1.0 else torch.lerp(source, matched, strength))
                    .permute(1, 2, 0)
                    .clamp_(0, 1)
                    .to(device=output_device, dtype=output_dtype)
                )
                report_progress(index + 1, frames)
        else:
            transform = cls._lab_transform(
                target, reference, device, stats, target_index, method == "reinhard_lab"
            )
            for index in range(frames):
                source = cls._to_lab(target, index, device)
                corrected = transform(source.view(channels, -1), index)
                result = (
                    color.lab_to_rgb(corrected.view(1, channels, height, width))
                    if strength == 1.0
                    else color.lab_to_rgb(
                        torch.lerp(source, corrected.view(1, channels, height, width), strength)
                    )
                )
                output[index] = (
                    result.squeeze(0)
                    .permute(1, 2, 0)
                    .clamp_(0, 1)
                    .to(device=output_device, dtype=output_dtype)
                )
                report_progress(index + 1, frames)
        return cls.outputs(image=output)
