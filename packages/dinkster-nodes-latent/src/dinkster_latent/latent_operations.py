"""Latent transforms and model denoising hooks with core node interfaces."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CORE_FLOAT,
    CORE_INT,
    INFERENCE_LATENT_OPERATION_TYPE,
    LATENT_TYPE,
    MODEL_TYPE,
    Formula,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    materialize_latent,
    report_log,
    with_identity_replacement,
)
from dinkster_pack_helpers.batch_resize import match_batch_counts
from dinkster_pack_helpers.latent_description import (
    PICTURE_ONLY_ERROR,
    latent_kind_facts,
    latent_operation_facts,
    latent_operation_rule,
    validate_latent_operation,
)

_LATENT = TypeExpr.concrete(LATENT_TYPE)


_OPERATION = TypeExpr.concrete(INFERENCE_LATENT_OPERATION_TYPE)


_MODEL = TypeExpr.concrete(MODEL_TYPE)


_CATEGORY = "model/latent/advanced/operations"


def _float(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
    step: float,
    *,
    optional: bool = False,
) -> Input:
    return Input(
        name,
        TypeExpr.concrete(CORE_FLOAT),
        default=default,
        required=not optional,
        widget=NumberWidget(min=minimum, max=maximum, step=step),
    )


class LatentApplyOperation(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.latent_apply_operation",
                category=_CATEGORY,
                body=(
                    Input("samples", _LATENT),
                    Input("operation", _OPERATION),
                    Output("LATENT", _LATENT, declared_facts=latent_kind_facts("samples")),
                ),
                validate=(latent_operation_rule("samples", "operation"),),
            ),
            "LatentApplyOperation",
        )

    @classmethod
    def execute(cls, *, samples: dict[str, Any], operation: Any) -> Mapping[str, object]:
        samples = materialize_latent(samples)
        validate_latent_operation(samples, operation)
        result = samples.copy()
        result["samples"] = operation(latent=samples["samples"])
        return cls.outputs(LATENT=result)


class LatentApplyOperationCFG(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.latent_apply_operation_cfg",
                category=_CATEGORY,
                body=(
                    Input("model", _MODEL),
                    Input("operation", _OPERATION),
                    _float("start_percent", 0.0, 0.0, 1.0, 0.001, optional=True),
                    _float("end_percent", 1.0, 0.0, 1.0, 0.001, optional=True),
                    Output(
                        "MODEL", _MODEL, declared_facts=latent_operation_facts("operation", "model")
                    ),
                ),
            ),
            "LatentApplyOperationCFG",
        )

    @classmethod
    def execute(
        cls, *, model: Any, operation: Any, start_percent: float = 0.0, end_percent: float = 1.0
    ) -> Mapping[str, object]:
        result = model.clone()
        sampling = result.get_model_object("model_sampling")
        sigma_start = sampling.percent_to_sigma(start_percent)
        sigma_end = sampling.percent_to_sigma(end_percent)

        def pre_cfg(args: dict[str, Any]) -> Any:
            def apply_operation(latent: Any) -> Any:
                roles = args.get("model_options", {}).get("latent_stream_roles", ())
                if not roles:
                    return operation(latent=latent)
                utils = importlib.import_module("dinkster_inference.utils")
                shapes = args["model"].latent_shapes
                payloads = (
                    [latent.reshape(latent.shape[0], *shapes[0][1:])]
                    if len(roles) == 1
                    else utils.unpack_latents(latent, shapes)
                )
                public = MultiStreamLatent[Any].from_pairs(zip(roles, payloads, strict=True))
                edited = operation(latent=public)
                return utils.pack_latents([edited.by_role(role) for role in roles])[0]

            outputs = args["conds_out"]
            sigma = args["sigma"][0].item()
            if sigma > sigma_start or sigma < sigma_end:
                return outputs
            if len(outputs) == 2:
                outputs[0] = apply_operation(outputs[0] - outputs[1]) + outputs[1]
            else:
                outputs[0] = apply_operation(outputs[0])
            return outputs

        cast(Any, pre_cfg).picture_only_error = getattr(operation, "picture_only_error", None)
        result.set_model_sampler_pre_cfg_function(pre_cfg)
        return cls.outputs(MODEL=result)


class LatentOperationBlend(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.latent_operation_blend",
                display_name="Latent Operation Blend",
                category=_CATEGORY,
                body=(
                    Input("reference", _LATENT),
                    _float("strength", 1.0, 0.0, 1.0, 0.01),
                    Output(
                        "LATENT_OPERATION",
                        _OPERATION,
                        declared_facts={"latent_kind_requirement": Formula('"any"')},
                    ),
                ),
            ),
            "LatentOperationBlend",
        )

    @classmethod
    def execute(cls, *, reference: dict[str, Any], strength: float) -> Mapping[str, object]:
        samples = materialize_latent(reference)["samples"]

        def blend(latent: Any, reference_samples: Any) -> Any:
            if strength == 0:
                return latent
            if isinstance(latent, MultiStreamLatent) or isinstance(
                reference_samples, MultiStreamLatent
            ):
                if (
                    not isinstance(latent, MultiStreamLatent)
                    or not isinstance(reference_samples, MultiStreamLatent)
                    or set(latent.roles) != set(reference_samples.roles)
                ):
                    raise ValueError("Blend needs matching latent stream roles.")
                streams = cast(MultiStreamLatent[Any], latent)
                targets = cast(MultiStreamLatent[Any], reference_samples)
                return MultiStreamLatent[Any].from_pairs(
                    (stream.role, blend(stream.payload, targets.by_role(stream.role)))
                    for stream in streams.streams
                )
            torch = importlib.import_module("torch")
            target = reference_samples.to(latent)
            if target.shape[2:] != latent.shape[2:]:
                target = torch.nn.functional.interpolate(
                    target, size=latent.shape[2:], mode="nearest"
                )
            target = match_batch_counts([target], count=latent.shape[0])[0]
            return torch.lerp(latent, target, strength)

        def match_reference(latent: Any, **kwargs: Any) -> Any:
            return blend(latent, samples)

        return cls.outputs(LATENT_OPERATION=match_reference)


class LatentOperationTonemapReinhard(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.latent_operation_tonemap_reinhard",
                category=_CATEGORY,
                body=(
                    _float("multiplier", 1.0, 0.0, 100.0, 0.01),
                    Output(
                        "LATENT_OPERATION",
                        _OPERATION,
                        declared_facts={"latent_kind_requirement": Formula('"any"')},
                    ),
                ),
            ),
            "LatentOperationTonemapReinhard",
        )

    @classmethod
    def execute(cls, *, multiplier: float) -> Mapping[str, object]:
        def tonemap(latent: Any, **kwargs: Any) -> Any:
            if isinstance(latent, MultiStreamLatent):
                return cast(MultiStreamLatent[Any], latent).map(tonemap)
            if getattr(latent, "is_nested", False):
                nested_tensor = importlib.import_module("dinkster_inference.nested_tensor")
                return nested_tensor.NestedTensor(tonemap(value) for value in latent.unbind())
            torch = importlib.import_module("torch")
            magnitude = (torch.linalg.vector_norm(latent, dim=1) + 0.0000000001)[:, None]
            normalized = latent / magnitude
            dims = list(range(1, magnitude.ndim))
            mean = torch.mean(magnitude, dim=dims, keepdim=True)
            std = torch.std(magnitude, dim=dims, keepdim=True)
            top = (std * 5 + mean) * multiplier
            magnitude *= 1.0 / top
            result = magnitude / (magnitude + 1.0)
            result *= top
            return normalized * result

        return cls.outputs(LATENT_OPERATION=tonemap)


class LatentOperationSharpen(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.latent_operation_sharpen",
                category=_CATEGORY,
                body=(
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "sharpen_radius",
                                TypeExpr.concrete(CORE_INT),
                                default=9,
                                widget=NumberWidget(min=1, max=31, step=1),
                            ),
                            _float(
                                "sigma",
                                1.0,
                                0.1,
                                10.0,
                                0.1,
                            ),
                            _float(
                                "alpha",
                                0.1,
                                0.0,
                                5.0,
                                0.01,
                            ),
                        ),
                    ),
                    Output(
                        "LATENT_OPERATION",
                        _OPERATION,
                        declared_facts={
                            "latent_kind_requirement": Formula('"picture"'),
                            "latent_kind_error": Formula(repr(PICTURE_ONLY_ERROR)),
                        },
                    ),
                ),
            ),
            "LatentOperationSharpen",
        )

    @classmethod
    def execute(cls, *, sharpen_radius: int, sigma: float, alpha: float) -> Mapping[str, object]:
        picture_only_error = PICTURE_ONLY_ERROR

        def sharpen(latent: Any, **kwargs: Any) -> Any:
            torch = importlib.import_module("torch")
            if not isinstance(latent, torch.Tensor) or latent.is_nested or latent.ndim != 4:
                raise ValueError(picture_only_error)
            luminance = (torch.linalg.vector_norm(latent, dim=1) + 1e-6)[:, None]
            normalized = latent / luminance
            channels = latent.shape[1]
            size = sharpen_radius * 2 + 1
            x, y = torch.meshgrid(
                torch.linspace(-1, 1, size, device=luminance.device),
                torch.linspace(-1, 1, size, device=luminance.device),
                indexing="ij",
            )
            distance = torch.sqrt(x * x + y * y)
            gaussian = torch.exp(-(distance * distance) / (2.0 * sigma * sigma))
            kernel = (gaussian / gaussian.sum()).to(torch.float32)
            center = size // 2
            kernel *= alpha * -10
            kernel[center, center] = kernel[center, center] - kernel.sum() + 1.0
            padded = torch.nn.functional.pad(normalized, (sharpen_radius,) * 4, "reflect")
            result = torch.nn.functional.conv2d(
                padded,
                kernel.repeat(channels, 1, 1).unsqueeze(1),
                padding=size // 2,
                groups=channels,
            )[:, :, sharpen_radius:-sharpen_radius, sharpen_radius:-sharpen_radius]
            return luminance * result

        cast(Any, sharpen).picture_only_error = picture_only_error
        return cls.outputs(LATENT_OPERATION=sharpen)


class ReplaceVideoLatentFrames(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.latent.replace_video_latent_frames",
                display_name="Replace Video Latent Frames",
                category="model/latent/batch",
                body=(
                    Input("destination", _LATENT),
                    Input("source", _LATENT, required=False),
                    Input(
                        "index",
                        TypeExpr.concrete(CORE_INT),
                        default=0,
                        widget=NumberWidget(min=-16384, max=16384, step=1),
                    ),
                    Output("LATENT", _LATENT),
                ),
            ),
            "ReplaceVideoLatentFrames",
        )

    @classmethod
    def execute(
        cls, *, destination: dict[str, Any], index: int = 0, source: dict[str, Any] | None = None
    ) -> Mapping[str, object]:
        if source is None:
            return cls.outputs(LATENT=destination)
        destination = materialize_latent(destination)
        materialized_source = materialize_latent(source)
        frames = destination["samples"].shape[2]
        source_frames = materialized_source["samples"].shape[2]
        if index < 0:
            index += frames
        if index > frames or index + source_frames > frames:
            report_log(
                "warning", f"Nothing was replaced: the source does not fit at position {index}."
            )
            return cls.outputs(LATENT=destination)
        result = materialized_source.copy()
        samples = destination["samples"].clone()
        samples[:, :, index : index + source_frames] = match_batch_counts(
            [materialized_source["samples"]], count=len(samples)
        )[0]
        result["samples"] = samples
        return cls.outputs(LATENT=result)
