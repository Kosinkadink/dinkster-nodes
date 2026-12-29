"""Native ComfyUI noise source and latent noising nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

from dinkster_api.v1 import (
    BooleanWidget,
    Input,
    Node,
    NodeSchema,
    NumberWidget,
    Output,
    initialize_inference_process,
    materialize_latent,
    with_identity_replacement,
)
from dinkster_pack_helpers.declaration_types import BOOLEAN as _BOOLEAN
from dinkster_pack_helpers.declaration_types import INT as _INT
from dinkster_pack_helpers.declaration_types import LATENT as _LATENT
from dinkster_pack_helpers.declaration_types import MODEL as _MODEL
from dinkster_pack_helpers.declaration_types import NOISE as _NOISE
from dinkster_pack_helpers.declaration_types import SIGMAS as _SIGMAS
from dinkster_pack_helpers.sampling_boundary import to_public, to_runtime

_CATEGORY = "model/sampling/noise"


_MAX_SEED = 0xFFFFFFFFFFFFFFFF


@dataclass(frozen=True)
class _RandomNoise:
    seed: int

    def generate_noise(self, latent: object) -> Any:
        return self.with_stream(latent)[0]

    def with_stream(self, latent: object) -> tuple[Any, dict[str, Any]]:
        """Return the noise and the keyword that hands its stream to the sampling it starts."""
        materialized = materialize_latent(latent)
        if not isinstance(materialized, Mapping):
            raise TypeError("latent must be a mapping")
        source = cast(Mapping[str, object], materialized)
        samples = source.get("samples")
        if samples is None:
            raise ValueError("latent is missing samples")
        initialize_inference_process()
        noise, stream = noise_with_stream(to_runtime(samples), self.seed, source.get("batch_index"))
        return to_public(noise, samples), stream


@dataclass(frozen=True)
class _EmptyNoise:
    seed: int = 0

    def generate_noise(self, latent: object) -> Any:
        materialized = materialize_latent(latent)
        if not isinstance(materialized, Mapping):
            raise TypeError("latent must be a mapping")
        source = cast(Mapping[str, object], materialized)
        samples = source.get("samples")
        if samples is None:
            raise ValueError("latent is missing samples")
        initialize_inference_process()
        sample = importlib.import_module("dinkster_inference.sample")
        return to_public(sample.prepare_empty_noise(to_runtime(samples)), samples)


def noise_with_stream(samples: Any, seed: int, batch_index: object) -> tuple[Any, dict[str, Any]]:
    """Return a sampling call's initial noise and the keyword that hands its stream to sampling.

    A sampler that draws noise during its steps continues the stream the initial noise
    came from, as it did when both came from the stream the seed had set. The stream
    belongs to this call: nothing else draws from it.
    """
    generator = importlib.import_module("dinkster_inference.sampling_seed").generator(seed)
    sample = importlib.import_module("dinkster_inference.sample")
    noise = sample.prepare_noise(samples, seed, batch_index, generator=generator)
    return noise, {"noise_generator": generator}


def source_noise(noise: Any, latent: object) -> tuple[Any, dict[str, Any]]:
    """Return a noise source's noise for one sampling call, with its stream when it has one.

    Random Noise holds a seed, not a stream: every call starts a stream of its own, so a
    source that feeds several samplers never hands one of them a stream another has drawn
    from. Any other source gives noise alone, and step noise falls back to the seed.
    """
    if isinstance(noise, _RandomNoise):
        return noise.with_stream(latent)
    return noise.generate_noise(latent), {}


def seeded_noise(seed: int, add_noise: bool) -> _RandomNoise | _EmptyNoise:
    # Stochastic samplers still use the seed when the initial noise is zero.
    return _RandomNoise(seed) if add_noise else _EmptyNoise(seed)


class RandomNoise(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.random_noise",
                category=_CATEGORY,
                body=(
                    Input(
                        "noise_seed",
                        _INT,
                        default=0,
                        widget=NumberWidget(min=0, max=_MAX_SEED),
                        after_run="fixed",
                        seed=True,
                    ),
                    Input(
                        "add_noise",
                        _BOOLEAN,
                        default=True,
                        widget=BooleanWidget(label_on="on", label_off="off"),
                    ),
                    Output("NOISE", _NOISE),
                ),
                display_name="Random Noise",
            ),
            "RandomNoise",
        )

    @classmethod
    def execute(cls, *, noise_seed: int, add_noise: bool = True) -> Mapping[str, object]:
        return cls.outputs(NOISE=seeded_noise(noise_seed, add_noise))


class DisableNoise(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.disable_noise",
                search_terms=("zero noise",),
                category=_CATEGORY,
                body=(Output("NOISE", _NOISE),),
                display_name="Disable Noise",
            ),
            "DisableNoise",
        )

    @classmethod
    def execute(cls) -> Mapping[str, object]:
        return cls.outputs(NOISE=_EmptyNoise())


class AddNoise(Node):
    @classmethod
    def define_schema(cls) -> NodeSchema:
        return with_identity_replacement(
            NodeSchema(
                node_type="dinkster.sampling.add_noise",
                category=_CATEGORY,
                body=(
                    Input("model", _MODEL),
                    Input("noise", _NOISE),
                    Input("sigmas", _SIGMAS),
                    Input("latent_image", _LATENT),
                    Output("LATENT", _LATENT),
                ),
                display_name="Add Noise",
            ),
            "AddNoise",
        )

    @classmethod
    def execute(
        cls, *, model: Any, noise: Any, sigmas: object, latent_image: object
    ) -> Mapping[str, object]:
        materialized_sigmas: Any = materialize_latent(sigmas)
        if len(materialized_sigmas) == 0:
            return cls.outputs(LATENT=latent_image)
        materialized = materialize_latent(latent_image)
        if not isinstance(materialized, Mapping):
            raise TypeError("latent_image must be a mapping")
        source = cast(Mapping[str, object], materialized)
        samples = source.get("samples")
        if samples is None:
            raise ValueError("latent_image is missing samples")
        initialize_inference_process()
        torch = importlib.import_module("torch")
        with torch.inference_mode():
            public_samples = samples
            samples = to_runtime(public_samples)
            noisy = to_runtime(noise.generate_noise(source))
            model_sampling = model.get_model_object("model_sampling")
            process_latent_out = model.get_model_object("process_latent_out")
            process_latent_in = model.get_model_object("process_latent_in")
            scale = (
                torch.abs(materialized_sigmas[0] - materialized_sigmas[-1])
                if len(materialized_sigmas) > 1
                else materialized_sigmas[0]
            )
            input_samples: Any = samples
            nested = getattr(input_samples, "is_nested", False)
            tensors = input_samples.unbind() if nested else (input_samples,)
            if any(torch.count_nonzero(tensor) > 0 for tensor in tensors):
                input_samples = process_latent_in(input_samples)
            noisy = model_sampling.noise_scaling(scale, noisy, input_samples)
            noisy = process_latent_out(noisy)
            if nested:
                noisy = type(noisy)(
                    torch.nan_to_num(tensor, nan=0.0, posinf=0.0, neginf=0.0)
                    for tensor in noisy.unbind()
                )
            else:
                noisy = torch.nan_to_num(noisy, nan=0.0, posinf=0.0, neginf=0.0)
        output = dict[str, object](source)
        output["samples"] = to_public(noisy, public_samples)
        return cls.outputs(LATENT=output)
