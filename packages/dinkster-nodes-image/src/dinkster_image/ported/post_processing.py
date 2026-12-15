"""Native ComfyUI batching and color-transfer nodes."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import replace
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_BOOLEAN,
    BooleanWidget,
    Choice,
    ComboOption,
    ComboWidget,
    Formula,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    ReplacementCase,
    ReplacementMigration,
    ReplacementPredicate,
    ReplacementRule,
    Section,
    TypeExpr,
    materialize_image,
    report_progress,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import (
    batch_count_input,
    match_batch_counts,
    match_image_channels,
)
from dinkster_pack_helpers.declaration_types import COMBO as _COMBO
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import IMAGE as _IMAGE
from dinkster_pack_helpers.declaration_types import INT as _INT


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
                _combo(
                    "method",
                    ("reinhard_lab", "mkl_lab", "histogram", "wavelet"),
                    "reinhard_lab",
                    doc=(
                        "reinhard_lab: match Lab mean and spread. mkl_lab: match Lab covariance. "
                        "histogram: match RGB histograms. wavelet: take low frequencies from "
                        "the reference, keeping fine detail. Needs the same picture as "
                        "reference (e.g. the input before upscaling) and ignores source_stats."
                    ),
                ),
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
                Section(
                    "details",
                    label="Details",
                    collapsed=True,
                    visible=Formula("source_stats == 'per_frame' or method == 'wavelet'"),
                    rows=(batch_count_input(),),
                ),
                Output("image", _IMAGE),
            ),
        )
        schema = with_identity_replacement(schema, "ColorTransfer")
        rules = list(schema.replacements)
        for source in ("ColorMatch", "ColorMatchV2"):
            methods = {"reinhard": "reinhard_lab", "mkl": "mkl_lab", "hm": "histogram"}
            if source == "ColorMatchV2":
                methods["reinhard_lab_gpu"] = "reinhard_lab"
            image_inputs = (
                ("image_ref", "image_target")
                if source == "ColorMatch"
                else ("image_target", "image_ref")
            )
            rules.append(
                ReplacementRule(
                    source,
                    migration=ReplacementMigration(
                        (*image_inputs, "method", "strength", "multithread")
                    ),
                    source_body=(
                        *(Input(name, _IMAGE) for name in image_inputs),
                        _combo("method", (*methods, "mvgd", "hm-mvgd-hm", "hm-mkl-hm"), "mkl"),
                        _number("strength", _FLOAT, 1.0, 0.0, 10.0, 0.01),
                        Input(
                            "multithread",
                            TypeExpr.concrete(CORE_BOOLEAN),
                            default=True,
                            widget=BooleanWidget(label_on="on", label_off="off"),
                        ),
                        Output("image", _IMAGE),
                    ),
                    cases=(
                        *(
                            ReplacementCase.build(
                                schema.node_type,
                                slot_variants={"source_stats": "per_frame"},
                                when=ReplacementPredicate.all_of(
                                    ReplacementPredicate.not_(
                                        ReplacementPredicate.input_connected("method")
                                    ),
                                    ReplacementPredicate.value_equals("method", old),
                                ),
                                inputs={
                                    **{
                                        name: MappingSource.copy(name)
                                        for name in (*image_inputs, "strength")
                                    },
                                    "method": MappingSource.constant(new),
                                },
                                outputs={"image": "image"},
                            )
                            for old, new in methods.items()
                        ),
                        ReplacementCase.build(
                            schema.node_type,
                            slot_variants={"source_stats": "per_frame"},
                            inputs={
                                name: MappingSource.copy(name)
                                for name in (*image_inputs, "strength")
                            },
                            outputs={"image": "image"},
                            warning="The color-matching method was replaced.",
                        ),
                    ),
                )
            )
        return replace(schema, replacements=tuple(rules))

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
                ref_lab = cls._to_lab(reference, index, device).view(channels, -1)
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
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        target = materialize_image(image_target)
        if strength == 0 or image_ref is None:
            return cls.outputs(image=target)
        torch = importlib.import_module("torch")
        color = importlib.import_module("kornia.color")
        target = match_image_channels(
            [target], kind="preserve", node="Transfer Color", needs_color=True
        )[0]
        reference = match_image_channels(
            [materialize_image(image_ref)], kind="color", node="Transfer Color"
        )[0]
        if source_stats.key == "per_frame" or method == "wavelet":
            target, reference = match_batch_counts(
                [target, reference], if_counts_differ, count=len(target)
            )
        management = importlib.import_module("dinkster_inference.model_management")
        device, output_device, output_dtype = (
            management.get_torch_device(),
            management.intermediate_device(),
            management.intermediate_dtype(),
        )
        output = torch.empty(target.shape, device=output_device, dtype=output_dtype)
        output[..., 3:] = target[..., 3:]
        target, reference = target[..., :3], reference[..., :3]
        frames, height, width, channels = target.shape
        stats, target_index = source_stats.key, cast("int", source_stats.get("target_index", 0))
        if method == "wavelet":
            reconstruct = importlib.import_module(
                "dinkster_inference.ldm.seedvr.color_fix"
            ).wavelet_reconstruction
            for index in range(frames):
                source = target[index : index + 1].to(device, dtype=torch.float32).movedim(-1, 1)
                ref = reference[index : index + 1].to(device, dtype=torch.float32)
                matched = reconstruct(source, ref.movedim(-1, 1))
                result = matched if strength == 1.0 else torch.lerp(source, matched, strength)
                output[index, ..., :3] = (
                    result[0].movedim(0, -1).clamp_(0, 1).to(output_device, output_dtype)
                )
                report_progress(index + 1, frames)
        elif method == "histogram":
            uniform = cls._histogram_transform(target, reference, device, stats, target_index)
            for index in range(frames):
                source = target[index].to(device, dtype=torch.float32).permute(2, 0, 1)
                flat = source.reshape(channels, -1)
                lut = uniform
                if lut is None:
                    ref = (
                        reference[index]
                        .to(device, dtype=torch.float32)
                        .permute(2, 0, 1)
                        .reshape(channels, -1)
                    )
                    lut = cls._histogram_lut(flat, ref)
                matched = lut.gather(1, (flat * 255).long().clamp(0, 255)).view(
                    channels, height, width
                )
                output[index, ..., :3] = (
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
                output[index, ..., :3] = (
                    result.squeeze(0)
                    .permute(1, 2, 0)
                    .clamp_(0, 1)
                    .to(device=output_device, dtype=output_dtype)
                )
                report_progress(index + 1, frames)
        return cls.outputs(image=output)
