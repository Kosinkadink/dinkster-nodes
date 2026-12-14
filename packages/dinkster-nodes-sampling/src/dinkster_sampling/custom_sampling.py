"""Native custom sampler nodes using the pinned inference sampling engine."""

from __future__ import annotations

import copy
import importlib
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    CONDITIONING_TYPE,
    CORE_BOOLEAN,
    CORE_FLOAT,
    CORE_INT,
    GUIDER_TYPE,
    LATENT_TYPE,
    MODEL_TYPE,
    NOISE_TYPE,
    SAMPLER_TYPE,
    SIGMAS_TYPE,
    BooleanWidget,
    Input,
    MultiStreamLatent,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    TypeExpr,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.latent_description import latent_kind_facts, latent_operation_rule
from dinkster_pack_helpers.sampling_boundary import (
    sampled_scale,
    sampling_model_options,
    to_public,
    to_runtime,
    validate_sampling_latent,
)

_BOOLEAN = TypeExpr.concrete(CORE_BOOLEAN)


_CONDITIONING = TypeExpr.concrete(CONDITIONING_TYPE)


_FLOAT = TypeExpr.concrete(CORE_FLOAT)


_GUIDER = TypeExpr.concrete(GUIDER_TYPE)


_INT = TypeExpr.concrete(CORE_INT)


_LATENT = TypeExpr.concrete(LATENT_TYPE)


_MODEL = TypeExpr.concrete(MODEL_TYPE)


_NOISE = TypeExpr.concrete(NOISE_TYPE)


_SAMPLER = TypeExpr.concrete(SAMPLER_TYPE)


_SIGMAS = TypeExpr.concrete(SIGMAS_TYPE)


_MAX_SEED = 0xFFFFFFFFFFFFFFFF


def _runtime() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.sample")


def _capture_x0(output: dict[str, object]) -> Any:
    def callback(_step: int, x0: object, _samples: object, _total_steps: int) -> None:
        output["x0"] = x0

    return callback


def _prepare_latent(
    model: Any, latent_image: object, *, model_negative: Any = None
) -> tuple[dict[str, object], object, object, object | None]:
    materialized = materialize_latent(latent_image)
    if not isinstance(materialized, Mapping):
        raise TypeError("latent_image must be a mapping")
    source = dict(cast(Mapping[str, object], materialized))
    validate_sampling_latent(source, model)
    if model_negative is not None:
        validate_sampling_latent(source, model_negative)
    public_samples = source.get("samples")
    if public_samples is None:
        raise ValueError("latent_image is missing samples")
    sample = _runtime()
    samples = sample.fix_empty_latent_channels(
        model,
        to_runtime(public_samples),
        source.get("downscale_ratio_spacial"),
        source.get("downscale_ratio_temporal"),
    )
    source["samples"] = to_public(samples, public_samples)
    return source, public_samples, samples, to_runtime(source.get("noise_mask"))


def _outputs(
    model: Any,
    latent: dict[str, object],
    public_samples: object,
    samples: object,
    x0_output: Mapping[str, object],
) -> Mapping[str, object]:
    output = dict(latent)
    sampled_scale(output, model)
    output["samples"] = to_public(samples, public_samples)
    if "x0" not in x0_output:
        return {"output": output, "denoised_output": output}
    denoised = dict(output)
    x0 = cast(Any, x0_output["x0"])
    if getattr(samples, "is_nested", False) and not getattr(x0, "is_nested", False):
        nested_tensor = importlib.import_module("dinkster_inference.nested_tensor")
        utils = importlib.import_module("dinkster_inference.utils")
        nested_samples = cast(Any, samples)
        x0 = nested_tensor.NestedTensor(
            utils.unpack_latents(x0, [sample.shape for sample in nested_samples.unbind()])
        )
    denoised["samples"] = to_public(model.model.process_latent_out(x0.cpu()), public_samples)
    return {"output": output, "denoised_output": denoised}


def _schema(node_type: str, inputs: tuple[Input | Section, ...]) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        category="model/sampling/custom",
        body=(
            *inputs,
            Output("output", _LATENT, declared_facts=latent_kind_facts("latent_image")),
            Output("denoised_output", _LATENT, declared_facts=latent_kind_facts("latent_image")),
        ),
        validate=(
            latent_operation_rule(
                "latent_image", "guider" if any(row.id == "guider" for row in inputs) else "model"
            ),
        ),
    )


class SamplerCustom(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_custom",
                (
                    Input("model", _MODEL),
                    Input(
                        "noise_seed",
                        _INT,
                        default=0,
                        widget=NumberWidget(min=0, max=_MAX_SEED),
                        after_run="fixed",
                        seed=True,
                    ),
                    Input(
                        "cfg",
                        _FLOAT,
                        default=8.0,
                        widget=NumberWidget(min=0.0, max=100.0, step=0.1, precision=2),
                    ),
                    Input("positive", _CONDITIONING),
                    Input("negative", _CONDITIONING),
                    Input("sampler", _SAMPLER),
                    Input("sigmas", _SIGMAS),
                    Input("latent_image", _LATENT),
                    Section(
                        "advanced",
                        label="Advanced",
                        collapsed=True,
                        rows=(
                            Input(
                                "add_noise",
                                _BOOLEAN,
                                default=True,
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                ),
            ),
            "SamplerCustom",
        )

    @classmethod
    def execute(
        cls,
        *,
        model: Any,
        add_noise: bool,
        noise_seed: int,
        cfg: float,
        positive: Any,
        negative: Any,
        sampler: Any,
        sigmas: Any,
        latent_image: object,
    ) -> Mapping[str, object]:
        sample = _runtime()
        latent, public_samples, samples, noise_mask = _prepare_latent(model, latent_image)
        if isinstance(public_samples, MultiStreamLatent):
            public_samples = cast(MultiStreamLatent[Any], public_samples)
            model = model.clone()
            model.model_options = sampling_model_options(model.model_options, public_samples)
        noise = (
            sample.prepare_noise(samples, noise_seed, latent.get("batch_index"))
            if add_noise
            else sample.prepare_empty_noise(samples)
        )
        x0_output: dict[str, object] = {}
        callback = _capture_x0(x0_output)
        sampled = sample.sample_custom(
            model,
            noise,
            cfg,
            sampler,
            materialize_latent(sigmas),
            positive,
            negative,
            samples,
            noise_mask=noise_mask,
            callback=callback,
            disable_pbar=True,
            seed=noise_seed,
        )
        return cls.outputs(**_outputs(model, latent, public_samples, sampled, x0_output))


class SamplerCustomAdvanced(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            _schema(
                "dinkster.sampling.sampler_custom_advanced",
                (
                    Input("noise", _NOISE),
                    Input("guider", _GUIDER),
                    Input("sampler", _SAMPLER),
                    Input("sigmas", _SIGMAS),
                    Input("latent_image", _LATENT),
                ),
            ),
            "SamplerCustomAdvanced",
        )

    @classmethod
    def execute(
        cls, *, noise: Any, guider: Any, sampler: Any, sigmas: Any, latent_image: object
    ) -> Mapping[str, object]:
        initialize_inference_process()
        latent, public_samples, samples, noise_mask = _prepare_latent(
            guider.model_patcher,
            latent_image,
            model_negative=getattr(guider, "uncond_model_patcher", None),
        )
        if isinstance(public_samples, MultiStreamLatent):
            public_samples = cast(MultiStreamLatent[Any], public_samples)
            guider = copy.copy(guider)
            guider.model_options = sampling_model_options(guider.model_options, public_samples)
        x0_output: dict[str, object] = {}
        callback = _capture_x0(x0_output)
        sampled = guider.sample(
            to_runtime(noise.generate_noise(latent)),
            samples,
            sampler,
            materialize_latent(sigmas),
            denoise_mask=noise_mask,
            callback=callback,
            disable_pbar=True,
            seed=noise.seed,
        )
        management = importlib.import_module("dinkster_inference.model_management")
        sampled = sampled.to(management.intermediate_device())
        return cls.outputs(
            **_outputs(guider.model_patcher, latent, public_samples, sampled, x0_output)
        )
