"""Conditioning metadata transforms shared by node packs."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, cast

from dinkster_inference_wire.conditioning_wire import ResidentConditioningCarrier

# Element types the runtime is told a text is held in, by the name of the tensor's.
_ELEMENT_TYPES = {"float64": "F64", "float32": "F32", "float16": "F16", "bfloat16": "BF16"}


def worker_conditioning(value: object) -> object:
    """Conditioning as a node of this worker is handed it: what a carrier that stays in
    the worker holds, or the value itself."""
    if type(value) is ResidentConditioningCarrier:
        return getattr(value.payload, "_dinkster_input_value", value.payload)
    return value


def element_type(tensor: Any) -> str:
    """The name the runtime knows a floating-point tensor's elements by."""
    name = _ELEMENT_TYPES.get(str(tensor.dtype).removeprefix("torch."))
    if name is None:
        raise ValueError(f"Native conditioning cannot be held as {tensor.dtype}")
    return name


def float32_copy_bytes(tensor: Any) -> int:
    """Bytes of the copy Python makes to hand ``tensor`` to the runtime as contiguous
    float32 in host memory: none when it already is that."""
    held = tensor.device.type == "cpu" and element_type(tensor) == "F32" and tensor.is_contiguous()
    return 0 if held else int(tensor.numel()) * 4


def single_text_conditioning(value: object) -> tuple[Any, Mapping[str, Any]]:
    entries = cast(list[list[Any]], value)
    if isinstance(value, list) and len(entries) == 1:
        text, metadata = entries[0]
        if hasattr(text, "numel") and isinstance(metadata, dict):
            return text, cast(Mapping[str, Any], metadata)
    raise ValueError("Expected one text conditioning tensor and its metadata")


def conditioning_set_values(
    conditioning: Sequence[Sequence[Any]], values: Mapping[str, object], *, append: bool = False
) -> list[list[Any]]:
    result: list[list[Any]] = []
    for entry in conditioning:
        metadata = entry[1].copy()
        for key, value in values.items():
            old_value = metadata.get(key)
            metadata[key] = old_value + value if append and old_value is not None else value
        result.append([entry[0], metadata])
    return result


def conditioning_set_values_with_timestep_range(
    conditioning: Sequence[Sequence[Any]],
    values: Mapping[str, object],
    start_percent: float = 0.0,
    end_percent: float = 1.0,
) -> Sequence[Sequence[Any]]:
    if start_percent > end_percent:
        logging.warning(
            "start_percent (%s) must be <= end_percent (%s)", start_percent, end_percent
        )
        return conditioning
    result: list[Sequence[Any]] = []
    # The sampler uses strict boundaries; each timestep must activate only one entry.
    epsilon = 1e-5
    for entry in conditioning:
        cond_start = entry[1].get("start_percent", 0.0)
        cond_end = entry[1].get("end_percent", 1.0)
        intersect_start = max(start_percent, cond_start)
        intersect_end = min(end_percent, cond_end)
        if intersect_start >= intersect_end:
            result.append(entry)
            continue
        if intersect_start > cond_start:
            result.extend(
                conditioning_set_values(
                    [entry], {"start_percent": cond_start, "end_percent": intersect_start - epsilon}
                )
            )
        result.extend(
            conditioning_set_values(
                [entry], {**values, "start_percent": intersect_start, "end_percent": intersect_end}
            )
        )
        if intersect_end < cond_end:
            result.extend(
                conditioning_set_values(
                    [entry], {"start_percent": intersect_end + epsilon, "end_percent": cond_end}
                )
            )
    return result
