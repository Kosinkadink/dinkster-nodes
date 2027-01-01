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

from .noise import noise_and_generator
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
) -> Mapping[str, object]:
    output = dict(latent)
    sampled_scale(output, model)
    output["samples"] = to_public(samples, public_samples)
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
        if add_noise:
            noise, generator = noise_and_generator(samples, noise_seed, latent.get("batch_index"))
            stream = {"noise_generator": generator}
        else:
            noise, stream = sample.prepare_empty_noise(samples), {}
        x0_output: dict[str, object] = {}
        with sampling_callback(x0_output) as callback:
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
                **stream,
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
        needed = needed_outputs()
        x0_output: dict[str, object] | None = (
            {} if needed is None or "denoised_output" in needed else None
        )
        # A noise source that draws from a generator may offer it with the noise. Any other
        # source gives noise alone, and noise drawn during the steps falls back to the seed.
        with_generator = getattr(noise, "generate_noise_with_generator", None)
        # A guider of another pack may define sample without the generator argument.
        accepted = inspect.signature(guider.sample).parameters.values()
        if with_generator is None or not any(
            p.name == "noise_generator" or p.kind is p.VAR_KEYWORD for p in accepted
        ):
            initial, stream = noise.generate_noise(latent), {}
        else:
            initial, generator = with_generator(latent)
            stream = {"noise_generator": generator}
        with sampling_callback(x0_output) as callback:
            sampled = guider.sample(
                to_runtime(initial),
                samples,
                sampler,
                materialize_latent(sigmas),
                denoise_mask=noise_mask,
                callback=callback,
                disable_pbar=True,
                seed=noise.seed,
                **stream,
            )
        management = importlib.import_module("dinkster_inference.model_management")
        sampled = sampled.to(management.intermediate_device())
        return cls.outputs(
            **_outputs(guider.model_patcher, latent, public_samples, sampled, x0_output)
        )
