"""Native custom sampler nodes using the pinned inference sampling engine."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Mapping
from typing import Any, cast

from dinkster_api.v1 import (
    BooleanWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    Section,
    initialize_inference_process,
    materialize_latent,
    needed_outputs,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import CONDITIONING as _CONDITIONING
from dinkster_pack_helpers.declaration_types import FLOAT as _FLOAT
from dinkster_pack_helpers.declaration_types import GUIDER as _GUIDER
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import NOISE as _NOISE
from dinkster_pack_helpers.declaration_types import SAMPLER as _SAMPLER
from dinkster_pack_helpers.declaration_types import SIGMAS as _SIGMAS
from dinkster_pack_helpers.sampling_boundary import sampled_scale, to_public, to_runtime

from .noise import adds_noise, record_noise_seed
from .progress import sampling_callback

_MAX_SEED = 0xFFFFFFFFFFFFFFFF


def _runtime() -> Any:
    initialize_inference_process()
    return importlib.import_module("dinkster_inference.sample")


def _prepare_latent(
    model: Any, latent_image: object
) -> tuple[dict[str, object], object, object, object | None]:
    materialized = materialize_latent(latent_image)
    if not isinstance(materialized, Mapping):
        raise TypeError("latent_image must be a mapping")
    source = dict(cast(Mapping[str, object], materialized))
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
    x0_output: Mapping[str, object] | None,
    seed: object,
    sigmas: Any,
    noised: bool,
) -> Mapping[str, object]:
    output = dict(latent)
    sampled_scale(output, model)
    output["samples"] = to_public(samples, public_samples)
    # Steps run from the second sigma on. One sigma alone runs none, but the sampler still
    # adds the initial noise scaled by it, which applies the seed unless the noise is
    # disabled or that sigma is 0: every noise scaling multiplies the noise by its sigma.
    count = sigmas.shape[-1]
    applied = count > 1 or (count == 1 and noised and float(sigmas[0]) != 0.0)
    record_noise_seed(output, seed, applied=applied)
    if x0_output is None:
        return {"output": output}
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


def _schema(
    node_type: str, inputs: tuple[Input | Section, ...], *, display_name: str = ""
) -> NodeSchema:
    return NodeSchema(
        node_type=node_type,
        category="model/sampling/custom",
        body=(*inputs, Output("output", _LATENT), Output("denoised_output", _LATENT)),
        occupies=("gpu",),
        display_name=display_name,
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
                        label="Initial Noise",
                        collapsed=True,
                        rows=(
                            Input(
                                "add_noise",
                                _BOOLEAN,
                                default=True,
                                tooltip=(
                                    "On: add seeded noise before sampling. Off: continue from "
                                    "the input latent without adding fresh initial noise."
                                ),
                                widget=BooleanWidget(label_on="on", label_off="off"),
                            ),
                        ),
                    ),
                ),
                display_name="Sampler Custom",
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
        noise_generator = (
            importlib.import_module("dinkster_inference.sampling_seed").generator(noise_seed)
            if add_noise
            else None
        )
        noise = (
            sample.prepare_noise(
                samples, noise_seed, latent.get("batch_index"), generator=noise_generator
            )
            if add_noise
            else sample.prepare_empty_noise(samples)
        )
        schedule: Any = materialize_latent(sigmas)
        x0_output: dict[str, object] = {}
        with sampling_callback(x0_output) as callback:
            sampled = sample.sample_custom(
                model,
                noise,
                cfg,
                sampler,
                schedule,
                positive,
                negative,
                samples,
                noise_mask=noise_mask,
                callback=callback,
                disable_pbar=True,
                seed=noise_seed,
                noise_generator=noise_generator,
            )
        return cls.outputs(
            **_outputs(
                model, latent, public_samples, sampled, x0_output, noise_seed, schedule, add_noise
            )
        )


class SamplerCustomAdvanced(Node):
    """Sample a NOISE source, optionally continuing its per-call random stream.

    Pack authors may provide generate_noise_with_generator(latent), returning
    (noise_tensor, cpu_torch_generator) after drawing that tensor. Each call
    must create its own seeded generator; do not store it on a reusable NOISE
    value or draw from Torch's global stream. Sampling continues from the
    returned generator's current state, without redrawing initial noise.

    The optional method is used only when callable and guider.sample accepts
    noise_generator or keyword arguments. Otherwise generate_noise(latent)
    supplies the tensor once and the guider receives seed, with no generator.
    This includes guiders whose signatures cannot be inspected. Both source
    methods must independently reproduce their tensor for the same latent
    and seed; a call never invokes both methods.
    """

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
                display_name="Sampler Custom Advanced",
            ),
            "SamplerCustomAdvanced",
        )

    @classmethod
    def execute(
        cls, *, noise: Any, guider: Any, sampler: Any, sigmas: Any, latent_image: object
    ) -> Mapping[str, object]:
        initialize_inference_process()
        latent, public_samples, samples, noise_mask = _prepare_latent(
            guider.model_patcher, latent_image
        )
        schedule: Any = materialize_latent(sigmas)
        needed = needed_outputs()
        x0_output: dict[str, object] | None = (
            {} if needed is None or "denoised_output" in needed else None
        )
        generate = getattr(noise, "generate_noise_with_generator", None)
        noise_options = {}
        accepts_generator = False
        if callable(generate):
            try:
                accepted = inspect.signature(guider.sample).parameters.values()
                accepts_generator = any(
                    p.name == "noise_generator"
                    and p.kind is not p.POSITIONAL_ONLY
                    or p.kind is p.VAR_KEYWORD
                    for p in accepted
                )
            except (TypeError, ValueError):
                pass
        if not callable(generate) or not accepts_generator:
            noise_tensor = noise.generate_noise(latent)
        else:
            noise_tensor, noise_generator = cast(tuple[Any, Any], generate(latent))
            noise_options["noise_generator"] = noise_generator
        with sampling_callback(x0_output) as callback:
            sampled = guider.sample(
                to_runtime(noise_tensor),
                samples,
                sampler,
                schedule,
                denoise_mask=noise_mask,
                callback=callback,
                disable_pbar=True,
                seed=noise.seed,
                **noise_options,
            )
        management = importlib.import_module("dinkster_inference.model_management")
        sampled = sampled.to(management.intermediate_device())
        return cls.outputs(
            **_outputs(
                guider.model_patcher,
                latent,
                public_samples,
                sampled,
                x0_output,
                noise.seed,
                schedule,
                adds_noise(noise),
            )
        )
