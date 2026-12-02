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
    Deprecation,
    Input,
    MappingSource,
    Node,
    NodeSchema,
    NumberWidget,
    Option,
    Output,
    Record,
    TypeExpr,
    materialize_latent,
    with_identity_replacement,
)

from .latent import float_input, replacement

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
    *,
    deprecated: bool = False,
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        display_name=display_name,
        category=category,
        body=(
            *inputs,
            Output("LATENT", _LATENT),
        ),
        deprecation=Deprecation("Deprecated in ComfyUI.") if deprecated else None,
        search_visibility="deprecated" if deprecated else "normal",
    )


def _reshape_latent_to(
    target_shape: tuple[int, ...],
    latent: Any,
    repeat_batch: bool = True,
    method: str = "bilinear",
) -> Any:
    utils = importlib.import_module("dinkster_inference.utils")
    if latent.shape[1:] != target_shape[1:]:
        latent = utils.common_upscale(latent, target_shape[-1], target_shape[-2], method, "center")
    return utils.repeat_to_batch_size(latent, target_shape[0]) if repeat_batch else latent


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
            ),
            "LatentMultiply",
        )

    @classmethod
    def execute(cls, *, samples: dict[str, Any], multiplier: float) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        result = samples.copy()
        result["samples"] = samples["samples"] * multiplier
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
                Output("LATENT", _LATENT),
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
    ) -> Mapping[str, object]:
        samples1, samples2 = materialize_latent(samples1), materialize_latent(samples2)
        torch = importlib.import_module("torch")
        result = samples1.copy()
        first = samples1["samples"]
        if first.shape[1:-2] != samples2["samples"].shape[1:-2]:
            raise ValueError("Latent channels and frame counts must match to combine them.")
        second = _reshape_latent_to(
            first.shape, samples2["samples"], method="bicubic" if how.key == "blend" else "bilinear"
        )
        values = cast(Mapping[str, Any], how)
        if how.key == "add":
            combined = first + second
        elif how.key == "subtract":
            combined = first - second
        elif how.key == "interpolate":
            ratio = float(values["ratio"])
            first_magnitude = torch.linalg.vector_norm(first, dim=1, keepdim=True)
            second_magnitude = torch.linalg.vector_norm(second, dim=1, keepdim=True)
            a = torch.nan_to_num(first / first_magnitude)
            b = torch.nan_to_num(second / second_magnitude)
            blended = a * ratio + b * (1 - ratio)
            normalized = torch.nan_to_num(
                blended / torch.linalg.vector_norm(blended, dim=1, keepdim=True)
            )
            combined = normalized * (first_magnitude * ratio + second_magnitude * (1 - ratio))
        else:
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
            combined = first * factor + blended * (1 - factor)
        result["samples"] = combined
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
            ),
            "LatentConcat",
        )

    @classmethod
    def execute(
        cls, *, samples1: dict[str, Any], samples2: dict[str, Any], dim: str
    ) -> Mapping[str, object]:
        samples1, samples2 = materialize_latent(samples1), materialize_latent(samples2)
        torch = importlib.import_module("torch")
        result = samples1.copy()
        first, second = samples1["samples"], samples2["samples"]
        second = importlib.import_module("dinkster_inference.utils").repeat_to_batch_size(
            second, first.shape[0]
        )
        if "-" in dim:
            first, second = second, first
        axis = -1 if "x" in dim else -2 if "y" in dim else -3
        result["samples"] = torch.cat((first, second), dim=axis)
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
        axis = source.ndim - (1 if dim == "x" else 2 if dim == "y" else 3)
        if index >= 0:
            index = min(index, source.shape[axis] - 1)
            amount = min(source.shape[axis] - index, amount)
        else:
            index = max(index, -source.shape[axis])
            amount = min(-index, amount)
        result["samples"] = torch.narrow(source, axis, index, amount)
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


class LatentBatch(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.latent.latent_batch",
                "Batch Latents (DEPRECATED)",
                (Input("samples1", _LATENT), Input("samples2", _LATENT)),
                "model/latent/batch",
                deprecated=True,
            ),
            "LatentBatch",
        )

    @classmethod
    def execute(cls, *, samples1: dict[str, Any], samples2: dict[str, Any]) -> Mapping[str, object]:
        samples1, samples2 = materialize_latent(samples1), materialize_latent(samples2)
        torch = importlib.import_module("torch")
        result = samples1.copy()
        first, second = samples1["samples"], samples2["samples"]
        second = _reshape_latent_to(first.shape, second, repeat_batch=False)
        result["samples"] = torch.cat((first, second), dim=0)
        result["batch_index"] = samples1.get(
            "batch_index", list(range(first.shape[0]))
        ) + samples2.get("batch_index", list(range(second.shape[0])))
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
            result["batch_index"] = [result.get("batch_index", [0])[0]] * samples["samples"].shape[
                0
            ]
        return cls.outputs(LATENT=result)
