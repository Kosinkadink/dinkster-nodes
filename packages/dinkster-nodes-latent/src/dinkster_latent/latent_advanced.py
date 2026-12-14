"""Advanced latent arithmetic, layout and batch operations."""

from __future__ import annotations

import importlib
import math
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_COMBO,
    CORE_FLOAT,
    CORE_INT,
    LATENT_TYPE,
    Choice,
    ComboOption,
    ComboWidget,
    Input,
    MappingSource,
    MultiStreamLatent,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    Section,
    TypeExpr,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import batch_count_input, match_batch_counts, resize_spatial
from dinkster_pack_helpers.latent_description import latent_kind_facts, select_temporal_description

from .latent import edit_video_stream, float_input, replacement

_LATENT = TypeExpr.concrete(LATENT_TYPE)


_INT = TypeExpr.concrete(CORE_INT)


_FLOAT = TypeExpr.concrete(CORE_FLOAT)


_COMBO = TypeExpr.concrete(CORE_COMBO)


_MAX_RESOLUTION = 16384


def _integer(name: str, default: int, minimum: int, maximum: int) -> Input:
    return Input(
        name,
        _INT,
        default=default,
        widget=NumberWidget(min=minimum, max=maximum, step=1),
    )


def _combo(name: str, options: tuple[str, ...], default: str | None = None) -> Input:
    return Input(
        name,
        _COMBO,
        default=default,
        widget=ComboWidget(tuple(ComboOption(option) for option in options)),
    )


def _schema(
    node_type: str,
    display_name: str,
    inputs: tuple[Input, ...],
    category: str,
    source: str,
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        body=(
            *inputs,
            Output("LATENT", _LATENT, declared_facts=latent_kind_facts(source)),
        ),
    )


class LatentMultiply(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.latent.latent_multiply",
                "LatentMultiply",
                (
                    Input("samples", _LATENT),
                    Input(
                        "multiplier",
                        _FLOAT,
                        default=1.0,
                        widget=NumberWidget(min=-10.0, max=10.0, step=0.01),
                    ),
                ),
                "model/latent/advanced",
                "samples",
            ),
            "LatentMultiply",
        )

    @classmethod
    def execute(cls, *, samples: dict[str, Any], multiplier: float) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        result = samples.copy()
        values = samples["samples"]
        result["samples"] = (
            cast(MultiStreamLatent[Any], values).map(lambda value: value * multiplier)
            if isinstance(values, MultiStreamLatent)
            else values * multiplier
        )
        return cls.outputs(LATENT=result)


class CombineLatents(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        schema = NodeSchema(
            node_type="dinkster.latent.combine_latents",
            display_name="Combine Latents",
            category="model/latent",
            body=(
                Input("samples1", _LATENT, label="latent 1"),
                Input("samples2", _LATENT, label="latent 2"),
                Choice(
                    "how",
                    default="add",
                    options=(
                        Option("add"),
                        Option("subtract"),
                        Option("interpolate", rows=(float_input("ratio", 1, 0, 1),)),
                        Option(
                            "blend",
                            rows=(
                                float_input("factor", 0.5, 0, 1),
                                _combo(
                                    "mode",
                                    ("normal", "multiply", "screen", "overlay", "soft_light"),
                                    "normal",
                                ),
                            ),
                        ),
                    ),
                ),
                Section(
                    "details",
                    label="Details",
                    collapsed=True,
                    rows=(batch_count_input(fixed_count=True),),
                ),
                Output("LATENT", _LATENT, declared_facts=latent_kind_facts("samples1")),
            ),
        )
        for source, how in (
            ("LatentAdd", "add"),
            ("LatentSubtract", "subtract"),
            ("LatentInterpolate", "interpolate"),
            ("LatentBlend", "blend"),
        ):
            inputs = {
                "samples1": MappingSource.copy("samples1"),
                "samples2": MappingSource.copy("samples2"),
                "how": MappingSource.constant(how),
            }
            if how == "interpolate":
                inputs["ratio"] = MappingSource.copy("ratio")
            elif how == "blend":
                inputs["factor"] = MappingSource.copy("blend_factor")
            schema = replacement(schema, source, inputs)
        return schema

    @classmethod
    def execute(
        cls,
        *,
        samples1: dict[str, Any],
        samples2: dict[str, Any],
        how: Record,
        if_counts_differ: str = "repeat the last",
    ) -> Mapping[str, object]:
        samples1, samples2 = materialize_latent(samples1), materialize_latent(samples2)
        torch = importlib.import_module("torch")
        result = samples1.copy()
        values = cast(Mapping[str, Any], how)

        def combine(first: Any, second: Any) -> Any:
            if how.key == "add":
                return first + second
            if how.key == "subtract":
                return first - second
            if how.key == "interpolate":
                ratio = float(values["ratio"])
                first_magnitude = torch.linalg.vector_norm(first, dim=1, keepdim=True)
                second_magnitude = torch.linalg.vector_norm(second, dim=1, keepdim=True)
                a = torch.nan_to_num(first / first_magnitude)
                b = torch.nan_to_num(second / second_magnitude)
                blended = a * ratio + b * (1 - ratio)
                normalized = torch.nan_to_num(
                    blended / torch.linalg.vector_norm(blended, dim=1, keepdim=True)
                )
                return normalized * (first_magnitude * ratio + second_magnitude * (1 - ratio))
            factor, mode = float(values["factor"]), str(values["mode"])
            if mode == "multiply":
                blended = first * second
            elif mode == "screen":
                blended = 1 - (1 - first) * (1 - second)
            elif mode == "overlay":
                blended = torch.where(
                    first <= 0.5, 2 * first * second, 1 - 2 * (1 - first) * (1 - second)
                )
            elif mode == "soft_light":
                blended = (1 - 2 * second) * first.square() + 2 * second * first
            else:
                blended = second
            return first * factor + blended * (1 - factor)

        first, second = samples1["samples"], samples2["samples"]
        if isinstance(first, MultiStreamLatent) or isinstance(second, MultiStreamLatent):
            if (
                not isinstance(first, MultiStreamLatent)
                or not isinstance(second, MultiStreamLatent)
                or set(first.roles) != set(second.roles)
            ):
                raise ValueError("Combine Latents needs matching latent stream roles.")
            streams = cast(MultiStreamLatent[Any], first)
            targets = cast(MultiStreamLatent[Any], second)
            combined: list[tuple[str, Any]] = []
            for stream in streams.streams:
                target = targets.by_role(stream.role)
                if stream.payload.shape[1:] != target.shape[1:]:
                    raise ValueError("Latent stream layouts must match to combine them.")
                target = match_batch_counts(
                    [target], if_counts_differ, count=stream.payload.shape[0]
                )[0]
                combined.append((stream.role, combine(stream.payload, target)))
            result["samples"] = MultiStreamLatent[Any].from_pairs(combined)
        else:
            if first.shape[1:-2] != second.shape[1:-2]:
                raise ValueError("Latent channels and frame counts must match to combine them.")
            second = resize_spatial(
                second,
                first.shape[-2:],
                Record(
                    "resize to the first",
                    {
                        "method": "bicubic" if how.key == "blend" else "bilinear",
                        "fit": "fill and crop",
                        "antialias": False,
                    },
                ),
            )
            second = match_batch_counts([second], if_counts_differ, count=first.shape[0])[0]
            result["samples"] = combine(first, second)
        return cls.outputs(LATENT=result)


class LatentConcat(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.latent.latent_concat",
                "LatentConcat",
                (
                    Input("samples1", _LATENT),
                    Input("samples2", _LATENT),
                    _combo("dim", ("x", "-x", "y", "-y", "t", "-t")),
                ),
                "model/latent/advanced",
                "samples1",
            ),
            "LatentConcat",
        )

    @classmethod
    def execute(
        cls, *, samples1: dict[str, Any], samples2: dict[str, Any], dim: str
    ) -> Mapping[str, object]:
        samples1, samples2 = materialize_latent(samples1), materialize_latent(samples2)
        if isinstance(samples1["samples"], MultiStreamLatent) or isinstance(
            samples2["samples"], MultiStreamLatent
        ):
            if dim in ("t", "-t"):
                raise ValueError(
                    "This latent holds sound and video. Separate them before joining in time."
                )
            if isinstance(samples2["samples"], MultiStreamLatent):
                streams = cast(MultiStreamLatent[Any], samples2["samples"])
                if "video" not in streams.roles:
                    raise ValueError("Latent Concat needs a video stream in its source.")
                video = {
                    **samples2.get("stream_metadata", {}).get("video", {}),
                    "samples": streams.by_role("video"),
                }
                if "noise_mask" in samples2:
                    video["noise_mask"] = samples2["noise_mask"].by_role("video")
                samples2 = video
            if isinstance(samples1["samples"], MultiStreamLatent):

                def concat_video(*, samples: dict[str, Any]) -> Mapping[str, object]:
                    return cls.execute(samples1=samples, samples2=samples2, dim=dim)

                return cls.outputs(LATENT=edit_video_stream(samples1, concat_video))
        torch = importlib.import_module("torch")
        result = samples1.copy()
        first, second = samples1["samples"], samples2["samples"]
        second = match_batch_counts([second], count=first.shape[0])[0]
        if "-" in dim:
            first, second = second, first
        axis = -1 if "x" in dim else -2 if "y" in dim else -3
        result["samples"] = torch.cat((first, second), dim=axis)
        if axis != -3 and samples1.get("description", {}).get("kind") == "video":
            if "noise_mask" in samples1 or "noise_mask" in samples2:
                masks: list[Any] = []
                for latent in (samples1, samples2):
                    value = latent["samples"]
                    mask = latent.get("noise_mask")
                    if mask is None:
                        mask = value.new_ones((value.shape[0], 1, *value.shape[2:]))
                    if mask.ndim == 3:
                        mask = mask.unsqueeze(1)
                    if mask.ndim == 4 and value.ndim == 5:
                        mask = mask.unsqueeze(2)
                    if mask.ndim != value.ndim or mask.shape[1] != 1:
                        raise ValueError("The noise mask dimensions must match its latent.")
                    if value.ndim == 5 and mask.shape[2] not in (1, value.shape[2]):
                        raise ValueError("The noise mask frame count must match its latent.")
                    mask = mask.to(device=first.device)
                    mask = resize_spatial(
                        mask,
                        value.shape[-2:],
                        Record(
                            "resize to the first",
                            {"method": "bilinear", "fit": "stretch", "antialias": False},
                        ),
                        mask=True,
                    )
                    mask = mask.expand(mask.shape[0], 1, *value.shape[2:])
                    masks.append(match_batch_counts([mask], count=first.shape[0])[0])
                if "-" in dim:
                    masks.reverse()
                result["noise_mask"] = torch.cat(masks, dim=axis)
        return cls.outputs(LATENT=result)


class LatentCut(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.latent.latent_cut",
                "LatentCut",
                (
                    Input("samples", _LATENT),
                    _combo("dim", ("x", "y", "t")),
                    _integer("index", 0, -_MAX_RESOLUTION, _MAX_RESOLUTION),
                    _integer("amount", 1, 1, _MAX_RESOLUTION),
                ),
                "model/latent/advanced",
                "samples",
            ),
            "LatentCut",
        )

    @classmethod
    def execute(
        cls, *, samples: dict[str, Any], dim: str, index: int, amount: int
    ) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        torch = importlib.import_module("torch")
        result = samples.copy()
        source = samples["samples"]
        if isinstance(source, MultiStreamLatent):
            streams = cast(MultiStreamLatent[Any], source)
            if dim == "t":
                raise ValueError(
                    "This latent holds sound and video. Separate them before cutting in time."
                )
            if "video" not in streams.roles:
                return cls.outputs(LATENT=result)
            video = {"samples": streams.by_role("video")}
            mask = samples.get("noise_mask")
            if mask is not None:
                video["noise_mask"] = mask.by_role("video")
            cut = cast(
                Mapping[str, Any],
                cls.execute(samples=video, dim=dim, index=index, amount=amount)["LATENT"],
            )
            result["samples"] = streams.replace("video", cut["samples"])
            if mask is not None:
                result["noise_mask"] = mask.replace("video", cut["noise_mask"])
            return cls.outputs(LATENT=result)
        description = samples.get("description", {})
        temporal = description.get("temporal")
        declared_time = dim == "t" and description.get("kind") == "video" and temporal is not None
        axis = source.ndim - (1 if dim == "x" else 2 if dim == "y" else 3)
        if declared_time and temporal is not None:
            axis = temporal["axis"]
        if index >= 0:
            index = min(index, source.shape[axis] - 1)
            amount = min(source.shape[axis] - index, amount)
        else:
            index = max(index, -source.shape[axis])
            amount = min(-index, amount)
        result["samples"] = torch.narrow(source, axis, index, amount)
        if declared_time:
            start = index if index >= 0 else source.shape[axis] + index
            selection = slice(start, start + amount)
            select_temporal_description(samples, result, axis, selection)
            if axis == 0 and "batch_index" in samples:
                result["batch_index"] = samples["batch_index"][selection]
        mask = samples.get("noise_mask")
        mask_axis = 0 if declared_time and axis == 0 else axis - source.ndim
        if (
            mask is not None
            and mask.ndim >= (1 if mask_axis == 0 else 4 if dim == "t" else -mask_axis)
            and mask.shape[mask_axis] != 1
            and mask.shape[mask_axis] == source.shape[axis]
        ):
            # ComfyUI core cuts only samples, stretching discarded mask frames on sampling.
            result["noise_mask"] = torch.narrow(mask, mask_axis, index, amount)
        return cls.outputs(LATENT=result)


class LatentCutToBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.latent.latent_cut_to_batch",
                "LatentCutToBatch",
                (
                    Input("samples", _LATENT),
                    _combo("dim", ("t", "x", "y")),
                    _integer("slice_size", 1, 1, _MAX_RESOLUTION),
                ),
                "model/latent/advanced",
                "samples",
            ),
            "LatentCutToBatch",
        )

    @classmethod
    def execute(cls, *, samples: dict[str, Any], dim: str, slice_size: int) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        result = samples.copy()
        source = samples["samples"]
        axis = source.ndim - (1 if dim == "x" else 2 if dim == "y" else 3)
        if axis < 2:
            return cls.outputs(LATENT=samples)
        split = source.movedim(axis, 1)
        if split.shape[1] < slice_size:
            slice_size = split.shape[1]
        elif split.shape[1] % slice_size != 0:
            split = split[:, : math.floor(split.shape[1] / slice_size) * slice_size]
        result["samples"] = split.reshape([-1, slice_size, *split.shape[2:]]).movedim(1, axis)
        return cls.outputs(LATENT=result)


class LatentBatchSeedBehavior(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.latent.latent_batch_seed_behavior",
                "LatentBatchSeedBehavior",
                (
                    Input("samples", _LATENT),
                    _combo("seed_behavior", ("random", "fixed"), "fixed"),
                ),
                "model/latent/advanced",
                "samples",
            ),
            "LatentBatchSeedBehavior",
        )

    @classmethod
    def execute(cls, *, samples: dict[str, Any], seed_behavior: str) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        result = samples.copy()
        if seed_behavior == "random":
            result.pop("batch_index", None)
        elif seed_behavior == "fixed":
            source = samples["samples"]
            if isinstance(source, MultiStreamLatent):
                streams = cast(MultiStreamLatent[Any], source)
                size = streams.streams[0].payload.shape[0]
                if any(stream.payload.shape[0] != size for stream in streams.streams):
                    raise ValueError("Latent streams must have matching clip counts to fix seeds.")
            else:
                size = source.shape[0]
            result["batch_index"] = [result.get("batch_index", [0])[0]] * size
        return cls.outputs(LATENT=result)
